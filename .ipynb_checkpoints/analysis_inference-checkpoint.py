"""
Inference cost of the trained LPD models (Computational Cost section). Run from the repository
root, on an otherwise idle GPU:

    python benchmark_inference.py --train_scan MicroPET
    python benchmark_inference.py --train_scan MiniPET --repeats 50
    python benchmark_inference.py --train_scan MicroPET --only 3d_glm_shift 3d_unet3d --seed 100

For every model (one training run per model: the cost depends on the architecture, not on the
weights) it reports
    parameters     total, dual (summed over the LPD iterations) and primal, counted from the model
    inference time mean / std / median over --repeats reconstructions of one volume, after
                   --warmup passes; torch.cuda.synchronize() before and after every timed pass
    inference mem  peak memory allocated by PyTorch during one reconstruction
                   (torch.cuda.max_memory_allocated), in total and above the model + input
Inference = one noisy Shepp-Logan sinogram (batch 1), float32, torch.no_grad(), model.eval().
With --mlem N the same is measured for N MLEM iterations, as a reference.

Every model is measured in isolation: built, loaded, timed and deleted before the next one, with
the CUDA cache emptied in between. Other processes on the GPU distort the time (not the memory
count), so the script reports the GPU memory used by others at the start and warns if the GPU
looks busy.

Writes outputs/LPD/<scanner tag>/analysis/inference_cost.csv and inference_rows.tex
(Dual & Graph & dual parameters & inference time & inference memory).
"""
import argparse
import csv
import gc
import os
import statistics
import sys
import time

import torch

sys.path.append(os.getcwd())

from loguru import logger

import array_api_compat.torch as xp
from analysis_lpd import (MODEL_LABELS, display, find_runs, group_models, load_states, mlem, plot_order,
                          poisson_noise, set_labels)
from lpd_training import BLUR_SIGMA_MM, PHANTOM_BOX_MM, build_model
from utils.scanners import get_scan
from utils.training_utils import get_shepp_logan_sino


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def free(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def count_params(model):
    """Total, dual and primal trainable parameters (by the name of the top-level submodule)."""
    total = dual = primal = 0
    tops = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        k = p.numel()
        total += k
        top = n.split(".")[0]
        tops[top] = tops.get(top, 0) + k
        if "dual" in top.lower():
            dual += k
        elif "primal" in top.lower():
            primal += k
    return total, dual, primal, tops


@torch.no_grad()
def measure(fn, device, warmup, repeats):
    """fn() runs one reconstruction. Returns (times in s, peak GB, peak above baseline GB)."""
    for _ in range(warmup):
        fn()
    sync(device)
    peak = extra = None
    if device.type == "cuda":
        free(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)              # model weights + input
        fn()
        sync(device)
        peak_b = torch.cuda.max_memory_allocated(device)
        peak, extra = peak_b / 1e9, (peak_b - base) / 1e9
    times = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - t0)
    return times, peak, extra


def split_label(key, exp):
    """'SG-GLM, local+shift' -> ('SG-GLM', 'local+shift'); 'UNet3D' -> ('UNet3D', '--')."""
    lab = display(key, exp)
    return tuple(lab.split(", ", 1)) if ", " in lab else (lab, "--")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_scan", default="MicroPET", help="scanner the models were trained on")
    p.add_argument("--slab_rings", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None, help="models (folder or model name) to include")
    p.add_argument("--seed", type=int, default=None,
                   help="training run to use per model (default: the first seed found)")
    p.add_argument("--weights", default="final", choices=["final", "best"])
    p.add_argument("--no_weights", action="store_true", help="random weights (same cost; skips loading)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--noise", type=float, default=0.5, help="Poisson noise level of the input sinogram")
    p.add_argument("--mlem", type=int, default=0, help="also time N MLEM iterations (0 = no)")
    p.add_argument("--force_cpu", action="store_true")
    args = p.parse_args()

    logger.remove(); logger.add(sys.stderr, level="WARNING")
    if args.force_cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
        print("WARNING: no CUDA device; times are CPU times and memory is not measured")
    else:
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = False                 # same kernels every pass
        free_b, total_b = torch.cuda.mem_get_info(device)
        others = (total_b - free_b) / 1e9
        print(f"GPU: {torch.cuda.get_device_name(device)}, {total_b / 1e9:.1f} GB; "
              f"in use before this script: {others:.2f} GB")
        if others > 1.0:
            print("WARNING: the GPU is in use by other processes; inference times may be inflated. "
                  "Run on an idle GPU for the reported numbers.")

    scan = get_scan(args.train_scan, device, args.slab_rings)
    norm_value = float(scan.proj.norm(xp, str(device))) ** 2
    root = f"outputs/LPD/{scan.tag()}"
    out_dir = os.path.join(root, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    runs = find_runs(root, args.only, None if args.seed is None else {args.seed})
    if not runs:
        sys.exit(f"No runs found in {root}" + (f" with seed {args.seed}" if args.seed is not None else ""))
    models = group_models(runs)
    set_labels(models)
    models = plot_order(models)

    # input: one noisy Shepp-Logan sinogram, as in the evaluation
    sino, _, _ = get_shepp_logan_sino(scan, device=device, box_mm=PHANTOM_BOX_MM, sigma_mm=BLUR_SIGMA_MM)
    noisy = poisson_noise(sino, args.noise, 0, device)
    x_in = noisy[None, None].to(device).float()                  # (1, 1, R, V, P)
    print(f"Input sinogram {tuple(noisy.shape)}, float32, batch 1; warm-up {args.warmup}, "
          f"timed {args.repeats} passes\n")

    rows = []
    for m in models:
        seed, folder, d = m["members"][0]                        # one run per model
        exp = m["exp"]
        dual_lab, graph_lab = split_label(m["key"], exp)
        model = None
        try:
            model = build_model(exp, scan, norm_value, device).float()
            if not args.no_weights:
                st = load_states([(folder, exp, d)], args.weights).get(folder)
                if st is not None:
                    model.load_state_dict(st["state"], strict=True)
            model.eval()
            total, dual, primal, tops = count_params(model)
            times, peak, extra = measure(lambda: model(x_in), device, args.warmup, args.repeats)
            row = dict(key=m["key"], run=folder, dual_net=dual_lab, graph=graph_lab, params=total,
                       dual_params=dual, primal_params=primal,
                       time_mean=statistics.mean(times), time_std=statistics.stdev(times) if len(times) > 1 else 0.0,
                       time_median=statistics.median(times), peak_gb=peak, peak_extra_gb=extra)
            rows.append(row)
            print(f"{display(m['key'], exp):28s} {folder:36s} time {row['time_mean']:.3f} ± {row['time_std']:.3f} s"
                  + (f" | peak {peak:.2f} GB ({extra:.2f} GB above model + input)" if peak is not None else "")
                  + f" | params dual {dual:,} / primal {primal:,} / total {total:,}")
            if dual == 0:
                print("   (no parameters under a 'dual*' submodule; top-level parameter counts: "
                      + ", ".join(f"{k} {v:,}" for k, v in tops.items()) + ")")
        except torch.cuda.OutOfMemoryError:
            print(f"{display(m['key'], exp):28s} {folder:36s} OUT OF MEMORY")
            rows.append(dict(key=m["key"], run=folder, dual_net=dual_lab, graph=graph_lab, oom=True))
        except Exception as e:
            print(f"{display(m['key'], exp):28s} {folder:36s} FAILED ({type(e).__name__}: {e})")
        finally:
            del model
            free(device)

    if args.mlem:
        times, peak, extra = measure(lambda: mlem(scan.proj, noisy, args.mlem), device, 1, args.repeats)
        rows.append(dict(key="mlem", run="-", dual_net=f"MLEM ({args.mlem} it.)", graph="--", params=0,
                         dual_params=0, primal_params=0, time_mean=statistics.mean(times),
                         time_std=statistics.stdev(times) if len(times) > 1 else 0.0,
                         time_median=statistics.median(times), peak_gb=peak, peak_extra_gb=extra))
        print(f"{'MLEM (' + str(args.mlem) + ' it.)':28s} {'':36s} time {statistics.mean(times):.3f} s"
              + (f" | peak {peak:.2f} GB" if peak is not None else ""))

    # ---- outputs
    cols = ["key", "run", "dual_net", "graph", "params", "dual_params", "primal_params",
            "time_mean", "time_std", "time_median", "peak_gb", "peak_extra_gb", "oom"]
    csv_path = os.path.join(out_dir, "inference_cost.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    lines = [f"% {scan.tag()}: Dual & Graph & Dual parameters & Inference time & Inference memory "
             f"(mean over {args.repeats} passes, float32, batch 1)"]
    last_group = None
    for r in rows:
        group = "2d" if r["key"].startswith("2d") else "3d" if r["key"].startswith("3d") else "other"
        if last_group is not None and group != last_group:
            lines.append("\\midrule")
        last_group = group
        if r.get("oom"):
            lines.append(f"{r['dual_net']} & {r['graph']} & -- & OOM & OOM \\\\")
            continue
        t = f"{r['time_mean']:.2f} $\\pm$ {r['time_std']:.2f} s"
        mem = f"{r['peak_gb']:.2f} GB" if r["peak_gb"] is not None else "--"
        params = f"{r['dual_params']:,}" if r["dual_params"] else "--"
        lines.append(f"{r['dual_net']} & {r['graph']} & {params} & {t} & {mem} \\\\")
    tex = "\n".join(lines)
    tex_path = os.path.join(out_dir, "inference_rows.tex")
    with open(tex_path, "w") as f:
        f.write(tex + "\n")
    print(f"\n{tex}\n\nSaved {csv_path} and {tex_path}")


if __name__ == "__main__":
    main()