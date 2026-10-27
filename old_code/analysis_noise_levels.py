
"""
Denoise the Shepp-Logan sinogram at several noise levels with every trained GLM 2 model
and compare them.
 
For each graph-type folder (local, plane_shift, ..., axial_both) under the scanner folder,
the weights with the most recent timestamp are used: <ts>_weights.pt, or
<ts>_best_val_weights.pt if the final weights don't exist (e.g. training still running).
Missing folders / folders without weights are skipped.
 
Outputs (in <scanner folder>/noise_eval/ by default):
    sino_comparison.png   top row: phantom + clean sinogram;
                          one row per noise level: noisy sinogram + each model's output
    metrics.png           MSE, PSNR and SSIM vs. noise level, one line per model
    metrics.csv           the numbers behind metrics.png
 
Run from the project root (like sino_denoising_2.py):
    python eval_noise_levels.py
    python eval_noise_levels.py outputs/GLM/SmallPETScanner_mrd2 --noise 0.1 0.5 1.0 --cpu
"""
import argparse
import csv
import inspect
import os
import re
import sys
from pathlib import Path
 
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.ndimage import gaussian_filter
 
DEFAULT_DIR = "outputs/GLM/SmallPETScanner_mrd2"
NOISE_LEVELS = [round(0.1 * i, 1) for i in range(1, 12)]   # 0.1, 0.2, ..., 1.1
 
# same colours / styles as plot_logs.py
GRAPH_ORDER = ["local",
               "plane/shift", "plane/interleave", "plane/both",
               "axial/shift", "axial/interleave", "axial/both"]
GRAPH_FOLDERS = [g.replace("/", "_") for g in GRAPH_ORDER]
GRAPH_COLORS = {
    "local":            "#3d3d3a",
    "plane/shift":      "#6da7ec",
    "plane/interleave": "#2a78d6",
    "plane/both":       "#184f95",
    "axial/shift":      "#f29a6c",
    "axial/interleave": "#eb6834",
    "axial/both":       "#a8431a",
}
LINESTYLES = {"shift": "-", "interleave": "--", "both": ":"}
MARKERS = {"local": "o", "plane": "s", "axial": "^"}
NOISY_LABEL = "noisy input"
NOISY_STYLE = dict(color="#a3a29a", ls="-.", marker=None)
 
WEIGHTS_RE = re.compile(r"^(\d{8}_\d{4,6})_(best_val_)?weights\.pt$")
 
 
# --------------------------------------------------------------------------- #
# Finding weights
# --------------------------------------------------------------------------- #
def find_weights(folder: Path) -> Path | None:
    """Latest timestamp in folder; prefer <ts>_weights.pt, fall back to <ts>_best_val_weights.pt."""
    by_ts: dict[str, dict[str, Path]] = {}
    for f in folder.glob("*weights.pt"):
        m = WEIGHTS_RE.match(f.name)
        if m:
            by_ts.setdefault(m.group(1), {})["best" if m.group(2) else "final"] = f
    if not by_ts:
        return None
    latest = by_ts[max(by_ts)]            # YYYYMMDD_HHMM sorts chronologically as text
    return latest.get("final") or latest.get("best")
 
 
# --------------------------------------------------------------------------- #
# Metrics (numpy, on the full (R, V, P) sinogram)
# --------------------------------------------------------------------------- #
def mse(pred: np.ndarray, clean: np.ndarray) -> float:
    return float(np.mean((pred - clean) ** 2))
 
 
def psnr(pred: np.ndarray, clean: np.ndarray) -> float:
    data_range = float(clean.max() - clean.min())
    return float(10 * np.log10(data_range ** 2 / max(mse(pred, clean), 1e-12)))
 
 
def ssim(pred: np.ndarray, clean: np.ndarray, sigma: float = 1.5) -> float:
    """Mean SSIM over the 2D (R, V) sinogram of every plane, Gaussian window (sigma 1.5),
    data range taken from the clean sinogram. Matches skimage's structural_similarity
    with gaussian_weights=True, use_sample_covariance=False, channel_axis=-1."""
    L = float(clean.max() - clean.min())
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    s = (sigma, sigma, 0)                 # filter R and V only, never across planes
 
    def blur(a):
        return gaussian_filter(a, sigma=s, truncate=3.5)
 
    x, y = pred.astype(np.float64), clean.astype(np.float64)
    mx, my = blur(x), blur(y)
    vx = blur(x * x) - mx * mx
    vy = blur(y * y) - my * my
    cxy = blur(x * y) - mx * my
    ssim_map = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    pad = int(3.5 * sigma + 0.5)          # skip the border, like skimage
    return float(ssim_map[pad:-pad, pad:-pad, :].mean())
 
 
# --------------------------------------------------------------------------- #
# Running the models
# --------------------------------------------------------------------------- #
def pick_device(force_cpu: bool):
    import torch
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
 
 
def evaluate(root: Path, noise_levels, seed: int, force_cpu: bool):
    import torch
    sys.path.append(os.getcwd())
    import utils.scanners as scanners
    from old_code.sino_graph import build_graph
    from utils.training_utils import get_shepp_logan_sino
    from models.glm import GLMNetwork
 
    device = pick_device(force_cpu)
    print(f"Using {device}")
 
    # scanner from the folder name, e.g. SmallPETScanner_mrd2. Always on CPU (parallelproj).
    m = re.match(r"(\w+?)_mrd(\d+)$", root.name)
    if not m:
        raise SystemExit(f"Can't read scanner / mrd from folder name '{root.name}'")
    scanner_cls = getattr(scanners, m.group(1))
    kwargs = {}
    if "max_ring_difference" in inspect.signature(scanner_cls.__init__).parameters:
        kwargs["max_ring_difference"] = int(m.group(2))
    scan = scanner_cls(torch.device("cpu"), **kwargs)
 
    # load every model that exists
    models = {}
    for folder in GRAPH_FOLDERS:
        sub = root / folder
        if not sub.is_dir():
            continue
        w = find_weights(sub)
        if w is None:
            print(f"{folder}: no weights found, skipped")
            continue
        graph_mode, _, axial = folder.partition("_")
        graph = build_graph(scan, graph_mode, axial or "shift")
        graph_kwargs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in graph.as_kwargs().items()}
        model = GLMNetwork(c_hidden=16, kernel_size=7, num_modules=3)
        model.load_state_dict(torch.load(w, map_location="cpu"))
        model.to(device).eval()
        models[folder.replace("_", "/")] = (model, graph_kwargs)
        print(f"{folder}: {w.name}")
    if not models:
        raise SystemExit(f"No weights found under {root}")
 
    # which slices to show (same choice as during training)
    direct = (torch.as_tensor(scan.lor_desc.start_plane_index)
              == torch.as_tensor(scan.lor_desc.end_plane_index)).nonzero().flatten()
    sino_slice = int(direct[len(direct) // 2])
    img_slice = scan.IMG_DEPTH // 2
 
    clean = img = None
    noisy, preds = {}, {label: {} for label in models}
    for nl in noise_levels:
        # same noise realisation for every model at a given level, reproducible across runs
        gen = torch.Generator().manual_seed(seed * 1000 + int(round(nl * 100)))
        x_clean, x_noisy, x_img = get_shepp_logan_sino(scan, device, noise_level=nl, generator=gen)
        if clean is None:
            clean, img = x_clean.cpu().numpy(), x_img.cpu().numpy()
        noisy[nl] = x_noisy.cpu().numpy()
        with torch.no_grad():
            for label, (model, graph_kwargs) in models.items():
                preds[label][nl] = model(x_noisy[None, None], **graph_kwargs)[0, 0].float().cpu().numpy()
        print(f"noise {nl:.1f} done")
 
    return dict(clean=clean, img=img, noisy=noisy, preds=preds,
                sino_slice=sino_slice, img_slice=img_slice)
 
 
def compute_metrics(res, noise_levels):
    rows = []
    for nl in noise_levels:
        for label, pred in [(NOISY_LABEL, res["noisy"][nl])] + [(l, p[nl]) for l, p in res["preds"].items()]:
            rows.append(dict(noise=nl, model=label, mse=mse(pred, res["clean"]),
                             psnr=psnr(pred, res["clean"]), ssim=ssim(pred, res["clean"])))
    return rows
 
 
# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_sino_grid(res, rows, noise_levels, out: Path):
    labels = list(res["preds"])
    ncols = 1 + len(labels)
    nrows = 1 + len(noise_levels)
    s, k = res["sino_slice"], res["img_slice"]
    clean_sl = res["clean"][:, :, s]
    vmin, vmax = 0.0, float(clean_sl.max())     # one colour scale for every sinogram tile
    lookup = {(r["noise"], r["model"]): r for r in rows}
 
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.75 * ncols, 1.75 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
 
    # top row: phantom + clean sinogram
    axes[0, 0].imshow(res["img"][:, k, :], cmap="bone", aspect="auto")
    axes[0, 0].set_title("Phantom (blurred)", fontsize=9)
    axes[0, 1].imshow(clean_sl, cmap="bone", vmin=vmin, vmax=vmax, aspect="auto")
    axes[0, 1].set_title("Clean sinogram", fontsize=9)
    for ax in axes[0, 2:]:
        ax.axis("off")
 
    for i, nl in enumerate(noise_levels, start=1):
        tiles = [(NOISY_LABEL, res["noisy"][nl])] + [(l, res["preds"][l][nl]) for l in labels]
        for j, (label, vol) in enumerate(tiles):
            ax = axes[i, j]
            ax.imshow(vol[:, :, s], cmap="bone", vmin=vmin, vmax=vmax, aspect="auto")
            r = lookup[(nl, label)]
            ax.set_xlabel(f"{r['psnr']:.1f} dB · {r['ssim']:.3f}", fontsize=7, labelpad=2)
            if i == 1:
                ax.set_title("Noisy" if label == NOISY_LABEL else label, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"noise {nl:.1f}", fontsize=9)
            if label != NOISY_LABEL:   # thin frame in the model's colour ties the column to metrics.png
                for spine in ax.spines.values():
                    spine.set_edgecolor(GRAPH_COLORS.get(label, "#3d3d3a"))
                    spine.set_linewidth(1.5)
 
    fig.suptitle(f"Graph comparison, Shepp-Logan denoising vs. noise level, GLM, Small PET, MRD=2, sinogram plane {s} (labels: PSNR · SSIM, full sinogram)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (1.75 * nrows)))   # leave room for the title
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
 
 
def plot_metrics(rows, labels, noise_levels, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharex=True)
    panels = [("mse", "MSE", True),
              ("psnr", "PSNR in dB", False),
              ("ssim", "SSIM", False)]
    for ax, (key, title, log_y) in zip(axes, panels):
        for label in [NOISY_LABEL] + labels:
            ys = [next(r[key] for r in rows if r["noise"] == nl and r["model"] == label) for nl in noise_levels]
            if label == NOISY_LABEL:
                st = NOISY_STYLE
            else:
                family, _, variant = label.partition("/")
                st = dict(color=GRAPH_COLORS.get(label, "#3d3d3a"), ls=LINESTYLES.get(variant, "-"),
                          marker=MARKERS.get(family, "o"))
            ax.plot(noise_levels, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=6, lw=1.8,
                    markeredgecolor="white", markeredgewidth=1, label=label)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Noise level")
        if log_y:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(True, color="#e4e4e0", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b5b4ac")
        ax.tick_params(colors="#55554f")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, title="Model", loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.suptitle("Graph comparison, Shepp-Logan denoising vs. noise level, GLM, Small PET, MRD=2,", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
 
 
def save_csv(rows, out: Path):
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["noise", "model", "mse", "psnr", "ssim"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out}")
 
 
def print_table(rows, labels, noise_levels):
    print(f"\nPSNR (dB) per noise level")
    print(f"{'model':<18}" + "".join(f"{nl:>7.1f}" for nl in noise_levels))
    for label in [NOISY_LABEL] + labels:
        vals = [next(r["psnr"] for r in rows if r["noise"] == nl and r["model"] == label) for nl in noise_levels]
        print(f"{label:<18}" + "".join(f"{v:>7.2f}" for v in vals))
 
 
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", default=DEFAULT_DIR, help=f"scanner folder (default: {DEFAULT_DIR})")
    parser.add_argument("--noise", type=float, nargs="+", default=NOISE_LEVELS, help="noise levels to test")
    parser.add_argument("--seed", type=int, default=0, help="seed for the Poisson noise")
    parser.add_argument("--cpu", action="store_true", help="run the models on CPU")
    parser.add_argument("--out", type=str, default=None, help="output folder (default: <root>/noise_eval)")
    args = parser.parse_args()
 
    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"Not found: {root}")
    out_dir = Path(args.out) if args.out else root / "noise_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
 
    res = evaluate(root, args.noise, args.seed, args.cpu)
    rows = compute_metrics(res, args.noise)
    labels = list(res["preds"])
 
    print_table(rows, labels, args.noise)
    save_csv(rows, out_dir / "metrics.csv")
    plot_sino_grid(res, rows, args.noise, out_dir / "sino_comparison.png")
    plot_metrics(rows, labels, args.noise, out_dir / "metrics.png")
 
 
if __name__ == "__main__":
    main()