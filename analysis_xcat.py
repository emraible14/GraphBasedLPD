"""
XCAT comparison: every trained LPD model and MLEM on an XCAT test image made by prepare_xcat.py.

The image is blurred and projected like the training data (BLUR_SIGMA_MM), Poisson noise is added
at each --noise level, and every run (all seeds; final and best-validation weights) and MLEM
reconstruct it. Runs, seeds and weights are found exactly as in analysis_lpd.py.

MLEM baseline (--mlem_iters), as in analysis_lpd.py
    auto (default): at every noise level MLEM is run up to --mlem_max_iters iterations and the
    iteration count with the lowest error to the true image (--mlem_criterion: MSE, which also
    maximises PSNR, or SSIM) is used, so every noise level gets its own count. The true image is
    used to choose it (an oracle), so MLEM is a best-case baseline. A number (e.g. --mlem_iters 20)
    uses that fixed count at every level; 0 disables MLEM.

Usage (from the project root)
    python analysis_xcat.py --xcat data/xcat_MiniPETScanner_mrd0_f0_z325.pt --train_scan MiniPET
    python analysis_xcat.py --xcat data/xcat_... --train_scan MiniPET --noise 0.25 0.5 1.0
    python analysis_xcat.py --xcat data/xcat_... --train_scan MiniPETSlab --slab_rings 12 --scan MiniPET
    python analysis_xcat.py --xcat data/xcat_... --train_scan MiniPET --replot     # figures from the cache
    python analysis_xcat.py --xcat data/xcat_... --train_scan MiniPET --seed 100   # only the runs of seed 100
    python analysis_xcat.py --xcat data/xcat_... --train_scan MiniPET --mlem_iters 20   # fixed MLEM count

Outputs in outputs/LPD/<training scanner>/analysis/xcat/
    xcat_nu<noise>_<scanner>_<weights>_s<seed>.png   truth, sinograms, MLEM and every model (one seed)
    xcat_views_nu<noise>_<scanner>_<weights>_s<seed>.png
                                                       one row per model: axial slice and the two
                                                       orthogonal slices (axis vertical / horizontal)
    xcat_mlem_iterations_<scanner>.png                 MLEM error vs iteration per noise level, with
                                                       the chosen count (--mlem_iters auto)
    xcat_metrics_<scanner>.csv                         MSE / PSNR / SSIM per model, seed, weights, noise
    cache_xcat_<scanner>_<weights>.pkl                 computed results, merged across runs

Noise levels already in the cache for every run are not recomputed, so
    --noise 0.25 0.5 1.0  after an earlier  --noise 0.5  only computes 0.25 and 1.0.
The noise realisation depends only on the level (and --seed), so results are comparable however
the levels are split over calls. --recompute forces all levels.
"""
import argparse
import copy
import csv
import gc
import os
import pickle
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
from matplotlib.gridspec import GridSpec

sys.path.append(os.getcwd())

from analysis_lpd import (GROUPS, METRICS, WEIGHT_LABEL, all_seeds, central, display, find_runs, group, group_models,
                          set_labels,
                          load_states, mlem_auto, mlem_name, plot_mlem_iterations, poisson_noise, row_labels,
                          seed_columns, seed_stats, seed_tag,
                          volume_metrics, metric_text, overview_figure)
from lpd_training import BLUR_SIGMA_MM, build_model
from utils.scanners import get_scan
from utils.training_utils import blur_mm, central_direct_plane

SCANNERS = ["SmallPET", "MiniPET", "MiniPETSlab", "MicroPET"]
CACHE_VERSION = 3          # 2: three orthogonal slices per reconstruction; 3: MLEM count per noise level


def scan_label(name, args):
    return f"{name}{args.slab_rings}" if name == "MiniPETSlab" else name


def mlem_setting(args):
    return (("auto", int(args.mlem_max_iters), args.mlem_criterion) if args.mlem_iters == "auto"
            else int(args.mlem_iters))


def data_key(args):
    """A cache made with another image / MLEM / noise seed is ignored."""
    return (CACHE_VERSION, os.path.abspath(args.xcat), os.path.getmtime(args.xcat), float(BLUR_SIGMA_MM),
            mlem_setting(args), int(args.noise_seed), args.views_at)


def case_key(nl):
    return f"nu{nl:g}"


def noise_seed(args, nl):
    """Depends only on the noise level, not on its position in --noise."""
    return args.noise_seed * 100_000 + int(round(nl * 1000))


def case_mlem_label(res, case):
    """'MLEM (k it.)' with the count used at this noise level."""
    return mlem_name(case.get("mlem_iters", res.get("mlem_iters")))


def view_point(img, where):
    """Voxel (w, d, h) the three slices pass through: the centre of the volume, or ('hot') the
    centre of the hottest region (voxels above half the maximum, e.g. the myocardium)."""
    v = img.detach().float().cpu().numpy()
    if where == "hot":
        idx = np.argwhere(v >= 0.5 * v.max())
        if len(idx):
            return tuple(int(round(x)) for x in idx.mean(axis=0))
    return tuple(n // 2 for n in v.shape)


def views(vol, at):
    """Axial slice (W, H) and the two orthogonal slices through the voxel at = (w, d, h):
    'W' = vol[w] (D, H), axis vertical; 'H' = vol[:, :, h] (W, D), axis horizontal."""
    v = vol.detach().float().cpu().numpy()
    w, d, h = at
    return {"axial": v[:, d, :], "W": v[w, :, :], "H": v[:, :, h]}


# --------------------------------------------------------------------------- #
# Evaluation: projection, noise and MLEM once; every model once for all weight kinds
# --------------------------------------------------------------------------- #
FAILURES = {}                     # folder -> reason, reported at the end


def evaluate(scan_name, img, runs, states_by_kind, levels, args, device, data_device):
    scan = get_scan(scan_name, data_device, args.slab_rings)
    grid = tuple(int(n) for n in scan.proj.in_shape)
    if tuple(img.shape) != grid:
        sys.exit(f"XCAT image {tuple(img.shape)} is not on the {scan_name} grid {grid}; "
                 f"make one with: python prepare_xcat.py <file.npy> --scan {scan_name}")
    norm_value = float(scan.proj.norm(xp, str(data_device))) ** 2
    plane = central_direct_plane(scan)

    img = img.to(data_device)
    clean = scan.proj(blur_mm(img, scan.VOXEL_SIZE, BLUR_SIGMA_MM))         # as the training data
    noisy = {nl: poisson_noise(clean, nl, noise_seed(args, nl), data_device) for nl in levels}
    at = view_point(img, args.views_at)                    # the same slices for every reconstruction

    base = {"scanner": scan_label(scan_name, args), "plane": plane, "data_key": data_key(args),
            "mlem_iters": args.mlem_iters, "xcat": os.path.basename(args.xcat),
            "voxel": tuple(float(v) for v in scan.VOXEL_SIZE),
            "view_point": at,
            "truth": {"image": central(img), "views": views(img, at), "vmax": float(img.max()),
                      "sino": clean[:, :, plane].cpu().numpy()},
            "cases": {}}
    use_mlem = args.mlem_iters == "auto" or int(args.mlem_iters) > 0
    for nl in levels:
        case = {"noise": nl, "input": noisy[nl][:, :, plane].cpu().numpy(), "recons": {}, "metrics": {}}
        if use_mlem:
            # auto: the count with the lowest error to the true image at this noise level
            k, (rec,), curve = mlem_auto(scan.proj, [noisy[nl]], [img], args)
            case["recons"]["MLEM"] = views(rec, at)
            case["metrics"]["MLEM"] = {m: float(v[0]) for m, v in volume_metrics(rec[None], img[None]).items()}
            case["mlem_iters"], case["mlem_curve"] = k, curve
            print(f"[{scan_name}] MLEM at noise level {nl:g}: {k} iterations")
        base["cases"][case_key(nl)] = case
    print(f"[{scan_name}] projected the XCAT image; MLEM done")

    results = {}
    for kind, states in states_by_kind.items():
        results[kind] = copy.deepcopy(base)
        results[kind]["weights"] = kind
        results[kind]["info"] = {n: (s["kind"], s["epoch"]) for n, s in states.items()}

    for name, exp, _ in runs:
        kinds = [k for k, st in states_by_kind.items() if name in st]
        if not kinds:
            FAILURES[name] = "no weights found (*_final_weights.pt, *_best_val_weights.pt or resume.pt)"
            continue
        model = None
        try:
            model = build_model(exp, scan, norm_value, device)
            for kind in kinds:
                model.load_state_dict(states_by_kind[kind][name]["state"], strict=True)
                model.eval()
                with torch.no_grad():
                    for nl in levels:
                        out = model(noisy[nl][None, None].to(device).float()).float().cpu()    # (1, W, D, H)
                        case = results[kind]["cases"][case_key(nl)]
                        case["recons"][name] = views(out[0], at)
                        case["metrics"][name] = {m: float(v[0]) for m, v in volume_metrics(out, img[None]).items()}
                print(f"[{scan_name}] {name} ({kind}): done")
        except Exception as e:
            FAILURES[name] = f"{type(e).__name__}: {e}"
            print(f"[{scan_name}] {name}: FAILED ({type(e).__name__}: {e})")
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def merge(cached, new):
    """Keep cached model results that were not recomputed (other seeds / noise levels)."""
    if not cached:
        return new
    out = {**cached, **{k: v for k, v in new.items() if k not in ("cases", "info")}}
    out["info"] = {**cached.get("info", {}), **new["info"]}
    cases = dict(cached.get("cases", {}))
    for k, n in new["cases"].items():
        if k in cases:
            for kk in ("recons", "metrics"):
                n[kk] = {**cases[k][kk], **n[kk]}
        cases[k] = n
    out["cases"] = cases
    return out


# --------------------------------------------------------------------------- #
# Figures, table, summary
# --------------------------------------------------------------------------- #
def plot_case(res, key, columns, path, subtitle):
    """Top row: true sinogram, noisy sinogram, true image, MLEM. Then one row per primal group."""
    case = res["cases"].get(key)
    if case is None or not columns:
        return
    truth = res["truth"]
    groups = {g: [(f, k) for f, k, e in columns if group(e) == g] for g in GROUPS}
    groups = {g: ns for g, ns in groups.items() if ns}
    ncols = max([4] + [len(ns) for ns in groups.values()])
    fig, gs = overview_figure(1 + len(groups), ncols)       # tight rows, no figure title
    vmax, smax = truth.get("vmax", 1.0), float(truth["sino"].max())       # max of the whole true volume

    def show(ax, data, title, sino=False):
        ax.imshow(data, cmap="bone", vmin=0, vmax=smax if sino else vmax, aspect="auto" if sino else None)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([])

    show(fig.add_subplot(gs[0, 0]), truth["sino"], f"True sinogram (plane {res['plane']})", True)
    show(fig.add_subplot(gs[0, 1]), case["input"], f"Noisy sinogram ($\\nu$ = {case['noise']:g})", True)
    show(fig.add_subplot(gs[0, 2]), truth["views"]["axial"], "True image")
    if "MLEM" in case["recons"]:
        mt = case["metrics"]["MLEM"]
        show(fig.add_subplot(gs[0, 3]), case["recons"]["MLEM"]["axial"],
             f"{case_mlem_label(res, case)}\n{metric_text(mt)}")
    first = []
    for r, (g, items) in enumerate(groups.items(), start=1):
        for c, (folder, k) in enumerate(items):
            ax = fig.add_subplot(gs[r, c])
            mt = case["metrics"][folder]
            show(ax, case["recons"][folder]["axial"], f"{k}\n{metric_text(mt)}")
            if c == 0:
                first.append(ax)
    row_labels(fig, first, [GROUPS[g] for g in groups])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_views(res, key, columns, path, subtitle):
    """Rows: true image, MLEM, then every model of one seed (2D primal first). Columns: central
    axial slice, slice with the scanner axis vertical, slice with it horizontal, in true
    proportions (voxel sizes) and one grey scale (0 .. true max)."""
    case = res["cases"].get(key)
    if case is None or not columns:
        return
    vw, vd, vh = res["voxel"]
    tv = res["truth"]["views"]
    W, H = tv["axial"].shape
    D = tv["W"].shape[0]
    rows = [("True image", tv, None)]
    if "MLEM" in case["recons"]:
        rows.append((case_mlem_label(res, case), case["recons"]["MLEM"], case["metrics"]["MLEM"]))
    rows += [(k, case["recons"][f], case["metrics"][f]) for f, k, _ in columns]
    vmax = res["truth"].get("vmax", 1.0)                    # max of the whole true volume (1 after prepare_xcat)

    # figure sized from the physical extent, so every panel box has the panel's true proportions
    s = 0.035                                               # inches per mm
    widths = [H * vh, H * vh, D * vd]                       # mm across each panel (80, 80, 40 on MiniPET)
    row_h = max(W * vw, D * vd)                             # mm, tallest panel of a row (80)
    head = 0.24                                             # inches: heading (model + metrics) above each row
    wgap, hgap, top = 0.12, 0.12 + head, 0.28 + head        # inches: between columns, rows; column titles
    n = len(rows)
    fig_w = s * sum(widths) + 2 * wgap
    fig_h = n * s * row_h + (n - 1) * hgap + top
    fig, axes = plt.subplots(n, 3, figsize=(fig_w, fig_h), squeeze=False,
                             gridspec_kw=dict(width_ratios=widths, wspace=wgap / (s * np.mean(widths)),
                                              hspace=hgap / (s * row_h)))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1 - top / fig_h)
    titles = ["axial", "axis vertical", "axis horizontal"]
    for r, (label, v, mt) in enumerate(rows):
        for c, (k, aspect) in enumerate((("axial", vw / vh), ("W", vd / vh), ("H", vw / vd))):
            ax = axes[r, c]
            ax.imshow(v[k], cmap="bone", vmin=0, vmax=vmax, aspect=aspect, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
    fig.canvas.draw()                                       # final axes positions (after the fixed aspects)
    for r, (label, _, mt) in enumerate(rows):               # heading above each row, left-aligned with it
        pos = axes[r, 0].get_position()
        text = label if mt is None else (f"{label}:   MSE {mt['MSE']:.2e}   ·   PSNR {mt['PSNR']:.1f} dB"
                                         f"   ·   SSIM {mt['SSIM']:.3f}")
        fig.text(pos.x0, pos.y1 + 0.04 / fig_h, text, ha="left", va="bottom", fontsize=9)
    y_titles = 1 - top / fig_h + (head + 0.05) / fig_h      # column titles above the first row's heading
    for c, t in enumerate(titles):
        pos = axes[0, c].get_position()
        fig.text((pos.x0 + pos.x1) / 2, y_titles, t, ha="center", va="bottom", fontsize=10)
    fig.text(0, 1 + 0.06 / fig_h, f"{res['scanner']}: XCAT, Poisson noise $\\nu$ = {case['noise']:g} ({subtitle})",
             ha="left", va="bottom", fontsize=11)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_mlem_curves(res, path):
    """MLEM error vs iteration at every noise level, with the chosen count (auto only)."""
    cases = {key: {"title": f"XCAT, $\\nu$ = {c['noise']:g}", "mlem_curve": c["mlem_curve"]}
             for key, c in sorted(res["cases"].items(), key=lambda kv: kv[1]["noise"]) if c.get("mlem_curve")}
    if cases:
        plot_mlem_iterations({"sl_cases": cases}, path)


def write_csv(res_by_kind, models, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "label", "seed", "folder", "weights", "noise_level", *METRICS])
        for i, (kind, res) in enumerate(res_by_kind.items()):
            for key, case in res["cases"].items():
                if "MLEM" in case["metrics"] and i == 0:             # MLEM does not depend on the weights
                    w.writerow(["MLEM", case_mlem_label(res, case), "", "", "", case["noise"],
                                *(f"{case['metrics']['MLEM'][m]:.6g}" for m in METRICS)])
                for m in models:
                    for s, folder, _ in m["members"]:
                        if folder in case["metrics"]:
                            w.writerow([m["key"], display(m["key"], m["exp"]), "" if s is None else s, folder, kind, case["noise"],
                                        *(f"{case['metrics'][folder][x]:.6g}" for x in METRICS)])


def print_summary(res, models):
    for key, case in sorted(res["cases"].items(), key=lambda kv: kv[1]["noise"]):
        print(f"\n[{res['scanner']}, {WEIGHT_LABEL[res['weights']]}] XCAT, noise level {case['noise']:g} "
              f"(mean ± std over seeds)")
        print(f"  {'model':32s} {'MSE':>21s}  {'PSNR':>15s}  {'SSIM':>14s}")
        rows = []
        if "MLEM" in case["metrics"]:
            rows.append((case_mlem_label(res, case), {m: [case["metrics"]["MLEM"][m]] for m in METRICS}))
        for m in models:
            vals = [case["metrics"][f] for _, f, _ in m["members"] if f in case["metrics"]]
            if vals:
                rows.append((display(m["key"], m["exp"]), {x: [v[x] for v in vals] for x in METRICS}))
        for name, per_seed in sorted(rows, key=lambda r: np.mean(r[1]["MSE"])):
            cells = []
            for x in METRICS:
                mean, std, n = seed_stats(per_seed[x])
                cells.append(f"{mean:10.3e} ± {std:8.1e}" if x == "MSE" else
                             f"{mean:7.2f} ± {std:5.2f}" if x == "PSNR" else f"{mean:6.3f} ± {std:5.3f}")
            print(f"  {name:32s} " + "  ".join(cells) + f"  n={n}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xcat", required=True, help="XCAT test image from prepare_xcat.py (.pt)")
    p.add_argument("--train_scan", default="MiniPET", choices=SCANNERS, help="scanner the models were trained on")
    p.add_argument("--scan", default=None, choices=SCANNERS, help="scanner to evaluate on (default: --train_scan)")
    p.add_argument("--slab_rings", type=int, default=12)
    p.add_argument("--noise", type=float, nargs="+", default=[0.5], help="Poisson noise levels")
    p.add_argument("--weights", nargs="+", default=["final", "best"], choices=["final", "best"])
    p.add_argument("--seeds", "--seed", dest="seeds", type=int, nargs="+", default=None,
                   help="training seed(s) of the runs to analyse, e.g. --seed 100 (default: all seeds)")
    p.add_argument("--only", nargs="*", default=None, help="models: folder names or names without _s<seed>")
    p.add_argument("--mlem_iters", default="auto",
                   help="'auto' (default): best iteration count per noise level, see --mlem_max_iters / "
                        "--mlem_criterion; a number: that fixed count everywhere; 0 disables MLEM")
    p.add_argument("--mlem_max_iters", type=int, default=100, help="auto: largest iteration count tried")
    p.add_argument("--mlem_criterion", default="MSE", choices=["MSE", "SSIM"],
                   help="auto: pick the count with the lowest MSE (= highest PSNR) or the highest SSIM")
    p.add_argument("--mlem_every", type=int, default=5,
                   help="auto with SSIM: evaluate SSIM every this many iterations (3D SSIM is slow)")
    p.add_argument("--noise_seed", type=int, default=0, help="seed of the Poisson noise realisation")
    p.add_argument("--replot", action="store_true", help="redraw figures from the cache only")
    p.add_argument("--recompute", action="store_true", help="recompute all noise levels, even if cached")
    p.add_argument("--views_at", default="hot", choices=["hot", "centre"],
                   help="slices through the hottest region (default) or the centre of the volume")
    p.add_argument("--force_cpu", action="store_true")
    args = p.parse_args()
    if args.mlem_iters != "auto":
        args.mlem_iters = int(args.mlem_iters)

    logger.remove(); logger.add(sys.stderr, level="WARNING")
    device = torch.device("cpu" if args.force_cpu or not torch.cuda.is_available() else "cuda")
    data_device = device
    scan_name = args.scan or args.train_scan
    kinds = list(dict.fromkeys(args.weights))

    train_scan = get_scan(args.train_scan, data_device, args.slab_rings)
    root = f"outputs/LPD/{train_scan.tag()}"
    out_dir = os.path.join(root, "analysis", "xcat")
    os.makedirs(out_dir, exist_ok=True)

    runs = find_runs(root, args.only, None if args.seeds is None else set(args.seeds))
    if not runs:
        available = all_seeds(group_models(find_runs(root, args.only)))
        sys.exit(f"No runs found in {root}" + (f" for seeds {args.seeds}; available seeds: "
                 f"{', '.join(map(str, available)) or 'none'}" if args.seeds else ""))
    models = group_models(runs)
    set_labels(models)                                       # MODEL_LABELS from analysis_lpd.py
    seeds = all_seeds(models)
    print(f"Found {len(runs)} runs of {len(models)} models in {root} (seeds {', '.join(map(str, seeds))}):")
    for m in models:
        print(f"  {m['key']:34s} -> {display(m['key']):28s} seeds {', '.join(str(s) for s, _, _ in m['members'])}")

    label = scan_label(scan_name, args)
    cache_path = lambda kind: os.path.join(out_dir, f"cache_xcat_{label}_{kind}.pkl")
    cached = {}
    for kind in kinds:
        c = {}
        if os.path.exists(cache_path(kind)):
            with open(cache_path(kind), "rb") as f:
                c = pickle.load(f)
            if c.get("data_key") != data_key(args):
                print(f"[{label}, {kind}] cache was made with another image / settings: ignoring it")
                c = {}
        cached[kind] = c

    if args.replot:
        res_by_kind = {k: c for k, c in cached.items() if c}
        if not res_by_kind:
            sys.exit("No cache to replot; run without --replot first")
    else:
        folders = [f for f, _, _ in runs]

        def cached_ok(nl):          # every run has results at this level, for every weight kind
            return all(case_key(nl) in cached[k].get("cases", {})
                       and all(f in cached[k]["cases"][case_key(nl)]["recons"] for f in folders) for k in kinds)
        levels = [nl for nl in args.noise if args.recompute or not cached_ok(nl)]
        skipped = [nl for nl in args.noise if nl not in levels]
        if skipped:
            print(f"noise levels {', '.join(f'{x:g}' for x in skipped)} already in the cache: not recomputed")
        if levels:
            img = torch.load(args.xcat, map_location="cpu", weights_only=False)
            img = (img["image"] if isinstance(img, dict) else img).float()
            print(f"XCAT image {tuple(img.shape)} from {args.xcat}; computing noise levels "
                  f"{', '.join(f'{x:g}' for x in levels)}; loading weights")
            states_by_kind = {kind: load_states(runs, kind) for kind in kinds}
            new = evaluate(scan_name, img, runs, states_by_kind, levels, args, device, data_device)
            res_by_kind = {}
            for kind in kinds:
                res_by_kind[kind] = merge(cached[kind], new[kind])
                with open(cache_path(kind), "wb") as f:
                    pickle.dump(res_by_kind[kind], f)
        else:
            res_by_kind = {k: c for k, c in cached.items() if c}

    for kind, res in res_by_kind.items():
        subtitle = f"{WEIGHT_LABEL[kind]}, models trained on {scan_label(args.train_scan, args)}"
        for key, case in res["cases"].items():
            for seed in seeds:
                cols = seed_columns(models, seed, case["recons"])
                plot_case(res, key, cols, os.path.join(out_dir, f"xcat_{key}_{label}_{kind}_{seed_tag(seed)}.png"),
                          f"{subtitle}, seed {seed}")
                plot_views(res, key, cols,
                           os.path.join(out_dir, f"xcat_views_{key}_{label}_{kind}_{seed_tag(seed)}.png"),
                           f"{subtitle}, seed {seed}")
        print_summary(res, models)
    if res_by_kind:                                          # MLEM does not depend on the weights
        plot_mlem_curves(next(iter(res_by_kind.values())),
                         os.path.join(out_dir, f"xcat_mlem_iterations_{label}.png"))
    write_csv(res_by_kind, models, os.path.join(out_dir, f"xcat_metrics_{label}.csv"))
    missing = sorted({f for f, _, _ in runs
                      if not any(f in case["recons"] for res in res_by_kind.values() for case in res["cases"].values())})
    if missing:
        print(f"\nWARNING: {len(missing)} run(s) found but not in the results (and figures):")
        for f in missing:
            print(f"  {f}: {FAILURES.get(f, 'not evaluated in this call; run without --replot')}")
    print(f"\nSaved figures and xcat_metrics_{label}.csv to {out_dir}")