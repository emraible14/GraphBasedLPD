"""
Compare trained LPD experiments on one scanner.

1. Noise sweep: every experiment is evaluated on the same fixed test images at noise
   levels 0.1 ... 1.2 (each image re-noised at exactly that level) -> MSE, PSNR, SSIM
   vs noise level, one line per experiment.
2. Training curves: parsed from the *_logs.log files (train loss, val loss, val PSNR,
   val SSIM, Shepp-Logan loss), all experiments overlaid, plus one panel per experiment.

Weights per experiment (newest file of each kind):
    --weights final (default): *_final_weights.pt  -> resume.pt (run still in progress)  -> *_best_val_weights.pt
    --weights best:            *_best_val_weights.pt -> final -> resume.pt
(final is skipped if resume.pt is newer, i.e. the final file is from an older run.)

Usage (from the project root, like lpd_training.py)
-----
    python analyze_lpd.py                              # SmallPET, all experiments found
    python analyze_lpd.py --weights best
    python analyze_lpd.py --n_test 20 --n_noise 12
    python analyze_lpd.py --logs_only                  # only the training curves (fast)
    python analyze_lpd.py --region central             # PSNR/SSIM on the central slice, as in training logs

Outputs go to outputs/LPD/<scanner>_mrd<k>/analysis/
"""
import argparse
import csv
import glob
import os
import re
import sys
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import array_api_compat.torch as xp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure

sys.path.append(os.getcwd())

from lpd_training import ALL_EXPERIMENTS, BLUR_KERNEL, EXPERIMENTS, SIGMA, build_model
from utils.dataset import RandomEllipsoids
from utils.scanners import MiniPETScanner, SmallPETScanner

# --------------------------------------------------------------------------- #
# Plot styling: colour = experiment family, marker = dual network, line style = primal
# (colour alone can't separate 9 experiments; the 4 family colours are a validated palette)
# --------------------------------------------------------------------------- #
FAMILY_COLOURS = {"2d": "#2a78d6", "3d": "#eb6834", "control": "#1baf7a", "glm_wide": "#eda100"}
FAMILY_OF = {e.name: fam for fam, exps in EXPERIMENTS.items() for e in exps}
DUAL_MARKER = {"UNet2D": "^", "UNet3D": "^", "GLM": "o", "GUNet": "s"}
PRIMAL_STYLE = {"UNet2D": "-", "UNet3D": "--"}
METRIC_COLOURS = {"train": "#2a78d6", "val": "#eb6834", "shepp-logan": "#1baf7a"}
GRID = dict(color="#d9d8d4", linewidth=0.6)


def style(name, exp):
    colour = FAMILY_COLOURS.get(FAMILY_OF.get(exp.name), "#52514e")
    pre = name != exp.name                              # e.g. 2d_glm_local_pre: hollow markers
    return dict(color=colour, linestyle=PRIMAL_STYLE[exp.primal],
                marker=DUAL_MARKER[exp.dual], markersize=5, linewidth=1.8,
                markerfacecolor="white" if pre else colour)


def family_legend(fig, ax, runs, **kw):
    """One legend column per family (columns padded so each family stays together)."""
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    groups = {}
    for name, exp, _ in runs:
        if name in by_label:
            groups.setdefault(FAMILY_OF.get(exp.name, "other"), []).append(name)
    rows = max(len(g) for g in groups.values())
    blank = plt.Line2D([], [], alpha=0)
    h, l = [], []
    for fam, names in groups.items():
        title = "$\\bf{" + fam.replace("_", "\\_") + "}$"          # bold family name as column header
        h += [plt.Line2D([], [], alpha=0)] + [by_label[n] for n in names] + [blank] * (rows - len(names))
        l += [title] + names + [""] * (rows - len(names))
    fig.legend(h, l, ncol=len(groups), frameon=False, **kw)


def tidy(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=11)
    ax.grid(True, **GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# --------------------------------------------------------------------------- #
# Finding runs and weights
# --------------------------------------------------------------------------- #
def find_runs(root, only=None):
    """Folders named like an experiment (or experiment + suffix, e.g. 3d_glm_shift_pre)."""
    names = sorted(ALL_EXPERIMENTS, key=len, reverse=True)
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "*/"))):
        folder = os.path.basename(d.rstrip("/"))
        base = next((e for e in names if folder == e or folder.startswith(e + "_")), None)
        if base and (only is None or folder in only):
            runs.append((folder, ALL_EXPERIMENTS[base], d))
    order = list(ALL_EXPERIMENTS)                       # same order as in lpd_training.py
    return sorted(runs, key=lambda r: (order.index(r[1].name), r[0]))


def _newest(d, *patterns):
    files = [f for p in patterns for f in glob.glob(os.path.join(d, p))]
    return max(files, key=os.path.getmtime) if files else None


def pick_weights(d, prefer="final"):
    """Return (path, kind) following the preference order in the module docstring."""
    final = _newest(d, "*_final_weights.pt", "*_final_results.pt")
    best = _newest(d, "*_best_val_weights.pt")
    resume = os.path.join(d, "resume.pt")
    resume = resume if os.path.exists(resume) else None
    if final and resume and os.path.getmtime(final) < os.path.getmtime(resume):
        final = None                                    # final file is from an older run
    order = [(final, "final"), (best, "best_val"), (resume, "resume"),]
    if prefer == "best":
        order = [(best, "best_val"), (final, "final"), (resume, "resume")]
    return next(((p, k) for p, k in order if p), (None, None))


def load_weights(model, path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    epoch = None
    if isinstance(state, dict) and "model" in state and "optimizer" in state:   # resume.pt
        epoch = state.get("epoch", -1) + 1
        state = state["model"]
    model.load_state_dict(state, strict=True)
    return epoch


# --------------------------------------------------------------------------- #
# Noise sweep
# --------------------------------------------------------------------------- #
def make_test_data(scan, data_device, noise_levels, n_test, seed, batch):
    """Same fixed images at every noise level (fixed=True seeds each index), cached on CPU."""
    data = {}
    for nl in noise_levels:
        ds = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=n_test,
                              noise_interval=(float(nl), float(nl)), kernel_size=BLUR_KERNEL,
                              sigma=SIGMA, seed=seed, fixed=True)
        data[nl] = [(s.cpu(), i.cpu()) for s, _, i in DataLoader(ds, batch_size=batch, shuffle=False)]
        print(f"  test data noise {nl:.2f}: {n_test} images")
    return data


@torch.no_grad()
def evaluate(model, batches, device, region):
    """Per-image MSE (whole volume), PSNR and SSIM (volume or central slice)."""
    mse, psnr, ssim = [], [], []
    for sino, img in batches:
        out = model(sino.to(device).float().unsqueeze(1)).float()          # (B, W, D, H)
        img = img.to(device).float()
        m = ((out - img) ** 2).flatten(1).mean(1)
        if region == "central":
            d = img.shape[2] // 2
            p, t = out[:, :, d, :].unsqueeze(1), img[:, :, d, :].unsqueeze(1)    # (B, 1, W, H)
        else:
            p, t = out.unsqueeze(1), img.unsqueeze(1)                          # (B, 1, W, D, H)
        mse_r = ((p - t) ** 2).flatten(1).mean(1)
        mse.append(m)
        psnr.append(10 * torch.log10(1.0 / mse_r.clamp_min(1e-12)))          # images in [0, 1]
        ssim.append(structural_similarity_index_measure(p, t, data_range=1.0, reduction="none"))
    return {k: torch.cat(v).cpu().numpy() for k, v in (("MSE", mse), ("PSNR", psnr), ("SSIM", ssim))}


def plot_noise_sweep(results, runs, noise_levels, path, region):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    units = {"MSE": "MSE (lower is better)", "PSNR": "PSNR [dB] (higher is better)",
             "SSIM": "SSIM (higher is better)"}
    for ax, metric in zip(axes, ("MSE", "PSNR", "SSIM")):
        for name, exp, _ in runs:
            if name in results:
                mean = results[name][metric].mean(axis=1)
                ax.plot(noise_levels, mean, label=name, **style(name, exp))
        where = "" if metric == "MSE" else f" ({region})"
        tidy(ax, "Noise level", units[metric], f"{metric}{where}")
    family_legend(fig, axes[0], runs, loc="lower center")
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_noise_csv(results, info, noise_levels, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "weights", "epoch", "noise_level", "metric", "mean", "std", "n"])
        for name, res in results.items():
            for metric, arr in res.items():
                for j, nl in enumerate(noise_levels):
                    w.writerow([name, info[name][0], info[name][1], f"{nl:.2f}", metric,
                                f"{arr[j].mean():.6g}", f"{arr[j].std():.6g}", arr.shape[1]])


# --------------------------------------------------------------------------- #
# Training curves from the log files
# --------------------------------------------------------------------------- #
NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf)"
EPOCH_RE = re.compile(rf"Epoch (\d+)/(\d+) - train {NUM} \| val {NUM} \| PSNR {NUM} \| SSIM {NUM}")
SL_RE = re.compile(rf"Shepp-Logan loss: {NUM}", re.IGNORECASE)


def parse_logs(d):
    """Merge all *_logs.log of a run (resumed runs write a new log each start).
    Files are read in time order and later epochs overwrite earlier ones; logs with a
    different total epoch count (e.g. the 1-epoch test run) are ignored."""
    per_file = []
    for f in sorted(glob.glob(os.path.join(d, "*_logs.log"))):
        rows, sl, last, total = {}, {}, None, None
        with open(f, errors="ignore") as fh:
            for line in fh:
                m = EPOCH_RE.search(line)
                if m:
                    last, total = int(m.group(1)), int(m.group(2))
                    rows[last] = [float(x) for x in m.groups()[2:]]       # train, val, psnr, ssim
                    continue
                m = SL_RE.search(line)
                if m and last is not None:
                    sl[last] = float(m.group(1))
        if rows:
            per_file.append((total, rows, sl))
    if not per_file:
        return None
    main_total = max(t for t, _, _ in per_file)
    rows, sl = {}, {}
    for t, r, s in per_file:
        if t == main_total:
            rows.update(r); sl.update(s)
    ep = np.array(sorted(rows))
    vals = np.array([rows[e] for e in ep])
    sl_ep = np.array(sorted(sl))
    return {"epoch": ep, "train": vals[:, 0], "val": vals[:, 1], "psnr": vals[:, 2],
            "ssim": vals[:, 3], "sl_epoch": sl_ep, "sl": np.array([sl[e] for e in sl_ep]),
            "total": main_total}


DUAL_COLOURS = {"UNet": "#2a78d6", "GLM": "#eb6834", "GUNet": "#1baf7a", "GLM64": "#eda100"}


def dual_style(name, exp):
    """Within a family row: colour = dual network (same dual -> same colour in every row),
    marker = dual, line style = primal; pretrained-Xi_0 runs get hollow markers."""
    st = style(name, exp)
    dual = "UNet" if exp.dual.startswith("UNet") else ("GLM64" if exp.glm_hidden == 64 else exp.dual)
    st["color"] = DUAL_COLOURS[dual]
    st["markerfacecolor"] = "white" if name != exp.name else DUAL_COLOURS[dual]
    return st


def plot_training_overlay(curves, runs, path, panels=None):
    """Rows = experiment families, columns = data set (train / validation / Shepp-Logan).
    Each column shares one y-scale across all rows, so families compare directly."""
    panels = panels or [("train", "Training data", True), ("val", "Validation data", True),
                        ("sl", "Shepp-Logan phantom", True)]
    families = [f for f in EXPERIMENTS
                if any(FAMILY_OF.get(e.name) == f and curves.get(n) is not None for n, e, _ in runs)]
    if not families:
        return
    fig, axes = plt.subplots(len(families), len(panels), figsize=(5.2 * len(panels), 3.4 * len(families)),
                             sharex=True, sharey="col", squeeze=False)
    for r, fam in enumerate(families):
        fam_runs = [(n, e) for n, e, _ in runs if FAMILY_OF.get(e.name) == fam and curves.get(n) is not None]
        for c_idx, (key, title, log) in enumerate(panels):
            ax = axes[r, c_idx]
            for name, exp in fam_runs:
                c = curves[name]
                x = c["sl_epoch"] if key == "sl" else c["epoch"]
                st = dual_style(name, exp)
                st["markevery"] = max(1, len(x) // 10)            # markers only identify the line
                ax.plot(x, c[key], label=name, **st)
            if log:
                ax.set_yscale("log")
            ylabel = "MSE" if log else title
            tidy(ax, "Epoch" if r == len(families) - 1 else "",
                 ylabel if c_idx == 0 else "", title if r == 0 else "")
        axes[r, -1].legend(loc="best", frameon=False, fontsize=9)
    fig.tight_layout(rect=(0.03, 0, 1, 1))
    # family name as a bold row label at the left edge of each row
    for r, fam in enumerate(families):
        pos = axes[r, 0].get_position()
        fig.text(0.012, (pos.y0 + pos.y1) / 2, fam, rotation=90, ha="center", va="center",
                 fontsize=12, fontweight="bold")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_training_per_run(curves, path):
    names = [n for n in curves if curves[n] is not None]
    if not names:
        return
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 3.8 * rows), sharey=True, squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        c = curves[name]
        ax.plot(c["epoch"], c["train"], color=METRIC_COLOURS["train"], linewidth=1.8, label="train")
        ax.plot(c["epoch"], c["val"], color=METRIC_COLOURS["val"], linewidth=1.8, label="val")
        ax.plot(c["sl_epoch"], c["sl"], color=METRIC_COLOURS["shepp-logan"], linewidth=1.8,
                marker="o", markersize=4, label="shepp-logan")
        ax.set_yscale("log")
        tidy(ax, "Epoch", "Loss (MSE)", f"{name}  ({c['epoch'].max()}/{c['total']} epochs)")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", default="SmallPET", choices=["SmallPET", "MiniPET"])
    parser.add_argument("--weights", default="final", choices=["final", "best"])
    parser.add_argument("--only", nargs="*", default=None, help="run folder names to include")
    parser.add_argument("--n_test", type=int, default=20, help="test images per noise level")
    parser.add_argument("--n_noise", type=int, default=12, help="noise levels between 0.1 and 1.2")
    parser.add_argument("--noise_min", type=float, default=0.1)
    parser.add_argument("--noise_max", type=float, default=1.2)
    parser.add_argument("--test_seed", type=int, default=5000, help="differs from train (0) and val (1000)")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--region", default="volume", choices=["volume", "central"],
                        help="PSNR/SSIM on the whole volume or the central slice (as in training logs)")
    parser.add_argument("--logs_only", action="store_true", help="skip the noise sweep")
    parser.add_argument("--force_cpu", action="store_true")
    args = parser.parse_args()

    logger.remove(); logger.add(sys.stderr, level="WARNING")      # keep build_model quiet

    if args.force_cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    data_device = torch.device("cpu") if device.type == "mps" else device
    print(f"Using {device} (projector / data on {data_device})")

    scan = SmallPETScanner(data_device) if args.scan == "SmallPET" else MiniPETScanner(data_device)
    root = f"outputs/LPD/{type(scan).__name__}_mrd{scan.MAX_RING_DIFFERENCE}"
    out_dir = os.path.join(root, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    runs = find_runs(root, args.only)
    if not runs:
        sys.exit(f"No experiment folders found in {root}")
    print(f"Found {len(runs)} runs in {root}: {', '.join(n for n, _, _ in runs)}")

    # ---- training curves from logs
    curves = {name: parse_logs(d) for name, _, d in runs}
    for name, c in curves.items():
        if c is None:
            print(f"  {name}: no training epochs found in the logs")
    plot_training_overlay(curves, runs, os.path.join(out_dir, "training_curves.png"))
    plot_training_overlay(curves, runs, os.path.join(out_dir, "validation_psnr_ssim.png"),
                          panels=[("psnr", "Validation PSNR [dB]", False),
                                  ("ssim", "Validation SSIM", False)])
    plot_training_per_run(curves, os.path.join(out_dir, "training_curves_per_experiment.png"))
    print(f"Saved training curves to {out_dir}")

    if args.logs_only:
        sys.exit(0)

    # ---- noise sweep
    noise_levels = np.round(np.linspace(args.noise_min, args.noise_max, args.n_noise), 4)
    print(f"Generating test data (seed {args.test_seed})...")
    test_data = make_test_data(scan, data_device, noise_levels, args.n_test, args.test_seed, args.batch)
    norm_value = float(scan.proj.norm(xp, str(data_device))) ** 2

    results, info = {}, {}
    for name, exp, d in runs:
        path, kind = pick_weights(d, args.weights)
        if path is None:
            print(f"  {name}: no weights found, skipped")
            continue
        try:
            model = build_model(exp, scan, norm_value, device)
            epoch = load_weights(model, path, device)
            model.eval()
            info[name] = (kind, epoch if epoch is not None else "")
            print(f"  {name}: {kind} weights {os.path.basename(path)}"
                  + (f" (epoch {epoch})" if epoch is not None else ""))
            per_noise = [evaluate(model, test_data[nl], device, args.region) for nl in noise_levels]
            results[name] = {m: np.stack([r[m] for r in per_noise]) for m in ("MSE", "PSNR", "SSIM")}
        except Exception as e:
            print(f"  {name}: FAILED ({e})")
        finally:
            model = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if not results:
        sys.exit("No experiments could be evaluated")

    plot_noise_sweep(results, runs, noise_levels, os.path.join(out_dir, f"noise_sweep_{args.weights}.png"), args.region)
    write_noise_csv(results, info, noise_levels, os.path.join(out_dir, f"noise_sweep_{args.weights}.csv"))

    # summary over all noise levels
    print(f"\n{'experiment':28s} {'weights':9s} {'MSE':>10s} {'PSNR':>7s} {'SSIM':>6s}   (mean over all noise levels, {args.region})")
    for name, res in sorted(results.items(), key=lambda kv: kv[1]["MSE"].mean()):
        print(f"{name:28s} {info[name][0]:9s} {res['MSE'].mean():10.3e} {res['PSNR'].mean():7.2f} {res['SSIM'].mean():6.3f}")
    print(f"\nSaved noise sweep plot and CSV to {out_dir}")