"""
Analysis of the trained LPD experiments.

Parts (run all by default, or pick some with flags):
    --curves        MSE over training (train / validation / Shepp-Logan) from the log files:
                      loss_curves_per_experiment.png  one panel per experiment, identical axes
                      loss_curves_by_dataset.png      rows 2d / 3d, columns train / val / Shepp-Logan
    --val_metrics   validation PSNR and SSIM over training (rows 2d / 3d)   -> val_psnr_ssim.png
    --noise_sweep   MSE / PSNR / SSIM on fixed test images at noise levels 0.1 ... 1.2 (+ MLEM),
                    for every scanner in --scans                          -> noise_sweep_<scanner>.png/.csv
    --shapes        a few random-ellipsoid test phantoms (as in training) with Poisson noise
                    (--shapes_noise): rows = phantoms, columns = true image, MLEM and every
                    model's reconstruction                               -> shapes_recon_<scanner>.png
    --sl            Shepp-Logan phantom with Poisson noise: true / noisy sinogram, true image,
                    MLEM and every model's reconstruction                -> sl_recon_<scanner>.png
    --sparse        Shepp-Logan phantom from a small number of sampled LORs (low-count list-mode
                    data histogrammed to a sinogram), one figure per --num_lors -> sl_sparse_<N>_<scanner>.png

Models are always the ones trained on --train_scan (default SmallPET; MiniPETSlab uses
--slab_rings). Evaluating them on another scanner tests how they transfer to a different
geometry: the same weights are rebuilt with that scanner's projector, graph and hierarchy.
Typical: train on MiniPETSlab, evaluate on the full MiniPET.

Data matches the training pipeline: phantoms in a PHANTOM_BOX_MM cube and an isotropic
BLUR_SIGMA_MM blur (lpd_training.py), so the same seed is the same physical object on every
scanner. Caches made with other data settings are ignored and recomputed.

Efficiency
    - each checkpoint is read from disk once and reused for every scanner
    - per scanner, each model is built once and runs every requested evaluation in one pass
    - the noise sweep generates each test phantom once and only re-draws the Poisson noise per level
    - computed results are cached in analysis/cache_<scanner>.pkl; --replot redraws figures
      from the cache without loading any model

Usage (from the project root, next to lpd_training.py)
-----
    python analyze_lpd.py                                   # everything, SmallPET + MiniPET
    python analyze_lpd.py --curves --val_metrics            # log-based plots only (fast)
    python analyze_lpd.py --sl --sparse --scans SmallPET
    python analyze_lpd.py --shapes --n_shapes 4 --shapes_noise 0.8 --scans MiniPETSlab
    python analyze_lpd.py --noise_sweep --n_test 10 --scans MiniPET --batch 1
    python analyze_lpd.py --replot                          # redraw all figures from the cache
    python analyze_lpd.py --train_scan MiniPETSlab --slab_rings 8 --scans MiniPET --batch 1
"""
import argparse
import csv
import gc
import glob
import os
import pickle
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
from matplotlib.gridspec import GridSpec
from torchmetrics.functional.image import structural_similarity_index_measure

sys.path.append(os.getcwd())

from lpd_training import ALL_EXPERIMENTS, BLUR_SIGMA_MM, PHANTOM_BOX_MM, build_model
from utils.dataset import RandomEllipsoids
from utils.scanners import Scanner, MiniPETScanner, MiniPETSlabScanner, SmallPETScanner
from utils.training_utils import central_direct_plane, get_shepp_logan_sino

SCANNERS = ["SmallPET", "MiniPET", "MiniPETSlab"]
CACHE_VERSION = 2          # bump when the evaluation data changes; old caches are then ignored

# --------------------------------------------------------------------------- #
# Styling
#   colour family = dual network (UNet blue, GLM orange, GUNet green); the darker shade +
#   dashed line marks the variant within a family (GLM-64 wide, control GUNet-local);
#   marker = dual network; hollow markers = runs with a pretrained first dual (_pre folders).
#   Rows: 2d = UNet2D primal, 3d = UNet3D primal (the control run has a UNet3D primal).
#   Colours validated (dataviz validator, all pairs, light mode).
# --------------------------------------------------------------------------- #
FAMILY_COLOURS = {"UNet": ("#2a78d6", "#2a78d6"),
                  "GLM": ("#eb6834", "#a8411a"),
                  "GUNet": ("#1baf7a", "#0f7552")}
FAMILY_MARKER = {"UNet": "^", "GLM": "o", "GUNet": "s"}
MLEM_STYLE = dict(color="#52514e", linestyle=":", linewidth=1.8, marker=None)
DATASET_STYLE = {"train": dict(color="#0b0b0b", linestyle="-", label="train"),
                 "val": dict(color="#52514e", linestyle="--", label="validation"),
                 "sl": dict(color="#52514e", linestyle=":", marker="o", markersize=3, label="Shepp-Logan")}
GROUPS = {"2d": "2D primal (UNet2D)", "3d": "3D primal (UNet3D)"}
GRID = dict(color="#d9d8d4", linewidth=0.6)


def family(exp):
    return "UNet" if exp.dual.startswith("UNet") else exp.dual


def is_variant(exp):
    return exp.glm_hidden == 64 or exp.name.startswith("ctrl")


def group(exp):
    return "2d" if exp.primal == "UNet2D" else "3d"


def is_pretrained(name):
    """Runs started from a pretrained first dual are stored in folders ending in _pre."""
    return name.endswith("_pre") or "_pre_" in name


def style(name, exp, n_points=None):
    fam, var = family(exp), is_variant(exp)
    colour = FAMILY_COLOURS[fam][int(var)]
    st = dict(color=colour, linestyle="--" if var else "-", linewidth=1.8,
              marker=FAMILY_MARKER[fam], markersize=5,
              markerfacecolor="white" if is_pretrained(name) else colour)
    if n_points:
        st["markevery"] = max(1, n_points // 10)
    return st


def tidy(ax, xlabel="", ylabel="", title=""):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    ax.grid(True, **GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def row_labels(fig, axes_col0, labels):
    for ax, lab in zip(axes_col0, labels):
        pos = ax.get_position()
        fig.text(0.012, (pos.y0 + pos.y1) / 2, lab, rotation=90, ha="center", va="center",
                 fontsize=12, fontweight="bold")


# --------------------------------------------------------------------------- #
# Runs and weights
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
    order = list(ALL_EXPERIMENTS)
    return sorted(runs, key=lambda r: (order.index(r[1].name), r[0]))


def _newest(d, *patterns):
    files = [f for p in patterns for f in glob.glob(os.path.join(d, p))]
    return max(files, key=os.path.getmtime) if files else None


def pick_weights(d, prefer="final"):
    """final -> resume.pt (run in progress) -> best_val; or best_val first with --weights best."""
    final = _newest(d, "*_final_weights.pt", "*_final_results.pt")
    best = _newest(d, "*_best_val_weights.pt")
    resume = os.path.join(d, "resume.pt")
    resume = resume if os.path.exists(resume) else None
    if final and resume and os.path.getmtime(final) < os.path.getmtime(resume):
        final = None                                    # final file is from an older run
    order = [(final, "final"), (resume, "resume"), (best, "best_val")]
    if prefer == "best":
        order = [(best, "best_val"), (final, "final"), (resume, "resume")]
    return next(((p, k) for p, k in order if p), (None, None))


def load_states(runs, prefer):
    """Read every checkpoint once (to CPU); reused for all scanners."""
    states = {}
    for name, _, d in runs:
        path, kind = pick_weights(d, prefer)
        if path is None:
            print(f"  {name}: no weights found, skipped")
            continue
        state = torch.load(path, map_location="cpu", weights_only=False)
        epoch = None
        if isinstance(state, dict) and "model" in state and "optimizer" in state:   # resume.pt
            epoch, state = state.get("epoch", -1) + 1, state["model"]
        states[name] = dict(state=state, kind=kind, epoch=epoch, file=os.path.basename(path))
        print(f"  {name}: {kind} weights {os.path.basename(path)}" + (f" (epoch {epoch})" if epoch else ""))
    return states


# --------------------------------------------------------------------------- #
# Log parsing
# --------------------------------------------------------------------------- #
NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf)"
EPOCH_RE = re.compile(rf"Epoch (\d+)/(\d+) - train {NUM} \| val {NUM} \| PSNR {NUM} \| SSIM {NUM}")
SL_RE = re.compile(rf"Shepp-Logan loss: {NUM}", re.IGNORECASE)


def parse_logs(d):
    """Merge all *_logs.log of a run (a resumed run writes a new log each start). Later files
    overwrite earlier epochs; logs with a different total epoch count (test runs) are ignored."""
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


# --------------------------------------------------------------------------- #
# Log-based figures
# --------------------------------------------------------------------------- #
def plot_curves_per_experiment(curves, runs, path):
    names = [n for n, _, _ in runs if curves.get(n) is not None]
    if not names:
        return
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.3 * cols, 3.6 * rows), sharex=True, sharey=True,
                             squeeze=False)
    for i, (ax, name) in enumerate(zip(axes.ravel(), names)):
        c = curves[name]
        ax.plot(c["epoch"], c["train"], linewidth=1.8, **DATASET_STYLE["train"])
        ax.plot(c["epoch"], c["val"], linewidth=1.8, **DATASET_STYLE["val"])
        ax.plot(c["sl_epoch"], c["sl"], linewidth=1.8, **DATASET_STYLE["sl"])
        ax.set_yscale("log")
        last_row = i >= len(names) - cols
        tidy(ax, "Epoch" if last_row else "", "MSE" if i % cols == 0 else "",
             f"{name}  ({c['epoch'].max()}/{c['total']} ep.)")
        ax.tick_params(labelbottom=True)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_curves_grid(curves, runs, path, panels, sharey):
    """Rows = 2d / 3d experiments, one column per panel (key, title, log)."""
    groups = [g for g in GROUPS if any(group(e) == g and curves.get(n) is not None for n, e, _ in runs)]
    if not groups:
        return
    fig, axes = plt.subplots(len(groups), len(panels), figsize=(5.4 * len(panels), 4.2 * len(groups)),
                             sharex=True, sharey=sharey, squeeze=False)
    for r, g in enumerate(groups):
        g_runs = [(n, e) for n, e, _ in runs if group(e) == g and curves.get(n) is not None]
        for c_idx, (key, title, log) in enumerate(panels):
            ax = axes[r, c_idx]
            for name, exp in g_runs:
                c = curves[name]
                x = c["sl_epoch"] if key == "sl" else c["epoch"]
                ax.plot(x, c[key], label=name, **style(name, exp, len(x)))
            if log:
                ax.set_yscale("log")
            tidy(ax, "Epoch" if r == len(groups) - 1 else "",
                 ("MSE" if log else title) if c_idx == 0 or sharey == "col" else "",
                 title if r == 0 else "")
        axes[r, -1].legend(loc="best", frameon=False, fontsize=9)
    fig.tight_layout(rect=(0.03, 0, 1, 1))
    row_labels(fig, axes[:, 0], [GROUPS[g] for g in groups])
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Data: test phantoms, Shepp-Logan, sparse sampling, MLEM
# --------------------------------------------------------------------------- #
def make_test_phantoms(scan, data_device, n_test, seed):
    """Clean (sinogram, image) pairs, generated ONCE; noise is added per level later."""
    ds = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=n_test, noise_interval=(1.0, 1.0),
                          phantom_box_mm=PHANTOM_BOX_MM, blur_sigma_mm=BLUR_SIGMA_MM, seed=seed, fixed=True)
    sinos, imgs = [], []
    for i in range(n_test):
        _, s, im = ds[i]
        sinos.append(s.float().cpu()); imgs.append(im.float().cpu())
    return torch.stack(sinos), torch.stack(imgs)


def poisson_noise(sino, level, seed, device):
    """Same noise model as RandomEllipsoids: Poisson(sino / level) * level."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    s = torch.clamp_min(sino.to(device), 0)
    return torch.poisson(s / level, generator=gen) * level


def sparse_sinogram(sino_clean, num_lors, seed, device):
    """Sample num_lors LORs with probability ~ Poisson(A x) (as generate_lors_from_image) and
    histogram them back into a sinogram. Scaled by sum(A x) / num_lors so its expectation matches
    the clean sinogram the networks were trained on. Returns (sinogram, equivalent noise level)."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    fwd = torch.clamp_min(sino_clean.to(device), 0)
    weights = torch.poisson(fwd, generator=gen).flatten()
    if weights.sum() <= 0:
        raise ValueError("Sinogram is empty. Ensure phantom is within scanner FOV.")
    idx = torch.multinomial(weights / weights.sum(), int(num_lors), replacement=True, generator=gen)
    counts = torch.bincount(idx, minlength=weights.numel()).float().reshape(fwd.shape)
    scale = float(fwd.sum()) / num_lors          # one count represents this much projected activity
    return counts * scale, scale


@torch.no_grad()
def mlem(proj, y, n_iter, eps=1e-8):
    """Plain MLEM on the (scaled) measured sinogram; x_0 = 1."""
    y = torch.clamp_min(y, 0).float()
    sens = proj.adjoint(torch.ones_like(y))
    x = torch.ones(tuple(proj.in_shape), device=y.device, dtype=y.dtype)
    for _ in range(n_iter):
        x = x * proj.adjoint(y / (proj(x) + eps)) / (sens + eps)
    return x


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def volume_metrics(pred, target):
    """Per-image MSE, PSNR (data range 1) and 3D SSIM; pred/target (B, W, D, H). Computed on CPU."""
    pred, target = pred.detach().float().cpu(), target.detach().float().cpu()
    mse = ((pred - target) ** 2).flatten(1).mean(1)
    psnr = 10 * torch.log10(1.0 / mse.clamp_min(1e-12))
    ssim = structural_similarity_index_measure(pred[:, None], target[:, None], data_range=1.0, reduction="none")
    return {"MSE": mse.numpy(), "PSNR": psnr.numpy(), "SSIM": ssim.numpy()}


def central(img):
    """Central axial slice of a (W, D, H) volume as numpy."""
    img = img.detach().float().cpu()
    return img[:, img.shape[1] // 2, :].numpy()


def scan_label(scan_name, args):
    """Name used in figure titles and file names, e.g. SmallPET, MiniPET, MiniPETSlab8."""
    return f"{scan_name}{args.slab_rings}" if scan_name == "MiniPETSlab" else scan_name


def data_key():
    """Identifies the evaluation data; a cache made with another key is recomputed."""
    return (CACHE_VERSION, float(PHANTOM_BOX_MM), float(BLUR_SIGMA_MM))


# --------------------------------------------------------------------------- #
# Evaluation for one scanner: every model once, all requested parts
# --------------------------------------------------------------------------- #
def evaluate_scanner(scan_name, runs, states, args, device, data_device, parts):
    if scan_name == 'SmallPET':
        scan = SmallPETScanner(data_device)
    elif scan_name == 'MiniPET':
        scan = MiniPETScanner(data_device)
    elif scan_name == 'MiniPETSlab':
        scan = MiniPETSlabScanner(data_device, num_rings=args.slab_rings)
    else:
        print(f"Incorrect scanner {scan_name} passed. Defaulting to 'SmallPET'")
        scan = SmallPETScanner(data_device)

    norm_value = float(scan.proj.norm(xp, str(data_device))) ** 2
    plane = central_direct_plane(scan)
    res = {"scanner": scan_label(scan_name, args), "plane": plane, "data_key": data_key(),
           "info": {n: (s["kind"], s["epoch"]) for n, s in states.items()}}
    batch = args.batch

    # ---------------- inputs (generated once)
    if "noise_sweep" in parts:
        print(f"[{scan_name}] generating {args.n_test} test phantoms (seed {args.test_seed})")
        sweep_sinos, sweep_imgs = make_test_phantoms(scan, data_device, args.n_test, args.test_seed)
        levels = np.round(np.linspace(args.noise_min, args.noise_max, args.n_noise), 4)
        noise_seed = lambda j, i: args.test_seed * 100_000 + j * 1_000 + i
        res["sweep"] = {"levels": levels, "models": {}, "mlem": None}

    if "shapes" in parts:
        # same phantom distribution as training; seed differs from train (0), val (1000) and sweep
        sh_seed = args.test_seed + 1
        print(f"[{scan_name}] generating {args.n_shapes} random-shape phantoms (seed {sh_seed}), "
              f"noise level {args.shapes_noise}")
        sh_sinos, sh_imgs = make_test_phantoms(scan, data_device, args.n_shapes, sh_seed)
        sh_noisy = [poisson_noise(sh_sinos[i], args.shapes_noise, sh_seed * 1_000 + i, data_device)
                    for i in range(args.n_shapes)]
        res["shapes"] = {"noise": args.shapes_noise, "seed": sh_seed,
                         "truth": [central(im) for im in sh_imgs],
                         "inputs": [s[:, :, plane].cpu().numpy() for s in sh_noisy],
                         "recons": {}, "metrics": {}}

    if "sl" in parts or "sparse" in parts:
        sl_sino, _, sl_img = get_shepp_logan_sino(scan, device=data_device, box_mm=PHANTOM_BOX_MM, sigma_mm=BLUR_SIGMA_MM)
        sl_inputs = {}                                               # key -> (sinogram, title)
        if "sl" in parts:
            sl_inputs["sl"] = (poisson_noise(sl_sino, args.sl_noise, args.seed, data_device),
                               f"Poisson noise, level {args.sl_noise}")
        if "sparse" in parts:
            for n in args.num_lors:
                s, scale = sparse_sinogram(sl_sino, n, args.seed + int(n), data_device)
                frac = float((s > 0).float().mean())
                sl_inputs[f"sparse_{int(n)}"] = (s, f"{int(n):,} sampled LORs ({frac:.1%} of bins non-zero, "
                                                    f"≈ noise level {scale:.2f})")
        res["sl_truth"] = {"image": central(sl_img), "sino": sl_sino[:, :, plane].cpu().numpy()}
        res["sl_cases"] = {k: {"title": t, "input": s[:, :, plane].cpu().numpy(), "recons": {}, "metrics": {}}
                           for k, (s, t) in sl_inputs.items()}

    # ---------------- MLEM baselines
    if args.mlem_iters > 0:
        if "noise_sweep" in parts and not args.no_sweep_mlem:
            print(f"[{scan_name}] MLEM on the noise sweep ({args.mlem_iters} it.)")
            per_level = []
            for j, nl in enumerate(levels):
                recon = torch.stack([mlem(scan.proj, poisson_noise(sweep_sinos[i], nl, noise_seed(j, i), data_device),
                                          args.mlem_iters) for i in range(args.n_test)])
                per_level.append(volume_metrics(recon, sweep_imgs))
            res["sweep"]["mlem"] = {m: np.stack([p[m] for p in per_level]) for m in ("MSE", "PSNR", "SSIM")}
        if "shapes" in parts:
            recs = [mlem(scan.proj, s, args.mlem_iters) for s in sh_noisy]
            res["shapes"]["recons"]["MLEM"] = [central(r) for r in recs]
            mt = volume_metrics(torch.stack(recs), sh_imgs)
            res["shapes"]["metrics"]["MLEM"] = [{m: float(mt[m][i]) for m in mt} for i in range(args.n_shapes)]
        if "sl" in parts or "sparse" in parts:
            for k, (s, _) in sl_inputs.items():
                rec = mlem(scan.proj, s, args.mlem_iters)
                case = res["sl_cases"][k]
                case["recons"]["MLEM"] = central(rec)
                case["metrics"]["MLEM"] = {m: float(v[0]) for m, v in volume_metrics(rec[None], sl_img[None]).items()}

    # ---------------- models: built once per scanner, every part in one pass
    for name, exp, _ in runs:
        if name not in states:
            continue
        model = None
        try:
            model = build_model(exp, scan, norm_value, device)
            model.load_state_dict(states[name]["state"], strict=True)
            model.eval()
            with torch.no_grad():
                if "noise_sweep" in parts:
                    per_level = []
                    for j, nl in enumerate(levels):
                        outs = []
                        for b in range(0, args.n_test, batch):
                            idx = range(b, min(b + batch, args.n_test))
                            noisy = torch.stack([poisson_noise(sweep_sinos[i], nl, noise_seed(j, i), data_device)
                                                 for i in idx])
                            outs.append(model(noisy.to(device).float().unsqueeze(1)).float().cpu())
                        per_level.append(volume_metrics(torch.cat(outs), sweep_imgs))
                    res["sweep"]["models"][name] = {m: np.stack([p[m] for p in per_level])
                                                    for m in ("MSE", "PSNR", "SSIM")}
                if "shapes" in parts:
                    outs = torch.cat([model(s[None, None].to(device).float()).float().cpu() for s in sh_noisy])
                    res["shapes"]["recons"][name] = [central(o) for o in outs]
                    mt = volume_metrics(outs, sh_imgs)
                    res["shapes"]["metrics"][name] = [{m: float(mt[m][i]) for m in mt}
                                                      for i in range(args.n_shapes)]
                if "sl" in parts or "sparse" in parts:
                    for k, (s, _) in sl_inputs.items():
                        out = model(s[None, None].to(device).float()).float().cpu()          # (1, W, D, H)
                        case = res["sl_cases"][k]
                        case["recons"][name] = central(out[0])
                        case["metrics"][name] = {m: float(v[0]) for m, v in volume_metrics(out, sl_img[None]).items()}
            print(f"[{scan_name}] {name}: done")
        except Exception as e:                       # e.g. out of memory on the larger scanner
            print(f"[{scan_name}] {name}: FAILED ({type(e).__name__}: {str(e).splitlines()[0][:150]})")
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()
    return res


# --------------------------------------------------------------------------- #
# Result figures
# --------------------------------------------------------------------------- #
def plot_noise_sweep(res, runs, path, train_scan):
    sw = res.get("sweep")
    if not sw or not sw["models"]:
        return
    levels = sw["levels"]
    groups = [g for g in GROUPS if any(group(e) == g and n in sw["models"] for n, e, _ in runs)]
    metrics = [("MSE", "MSE (lower is better)"), ("PSNR", "PSNR [dB] (higher is better)"),
               ("SSIM", "SSIM (higher is better)")]
    fig, axes = plt.subplots(len(groups), 3, figsize=(16, 4.4 * len(groups)), sharex=True, sharey="col",
                             squeeze=False)
    for r, g in enumerate(groups):
        for c_idx, (m, label) in enumerate(metrics):
            ax = axes[r, c_idx]
            if sw["mlem"] is not None:
                ax.plot(levels, sw["mlem"][m].mean(axis=1), label="MLEM", **MLEM_STYLE)
            for name, exp, _ in runs:
                if group(exp) == g and name in sw["models"]:
                    ax.plot(levels, sw["models"][name][m].mean(axis=1), label=name, **style(name, exp))
            tidy(ax, "Noise level" if r == len(groups) - 1 else "", label, m if r == 0 else "")
        axes[r, -1].legend(loc="best", frameon=False, fontsize=9)
    fig.suptitle(f"{res['scanner']}: mean over {sw['models'][next(iter(sw['models']))]['MSE'].shape[1]} test images "
                 f"(models trained on {train_scan})", x=0.03, ha="left", fontsize=12)
    fig.tight_layout(rect=(0.03, 0, 1, 0.97))
    row_labels(fig, axes[:, 0], [GROUPS[g] for g in groups])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_noise_csv(res, path):
    sw = res.get("sweep")
    if not sw:
        return
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "weights", "epoch", "noise_level", "metric", "mean", "std", "n"])
        entries = dict(sw["models"])
        if sw["mlem"] is not None:
            entries["MLEM"] = sw["mlem"]
        for name, r in entries.items():
            kind, ep = res["info"].get(name, ("", ""))
            for m, arr in r.items():
                for j, nl in enumerate(sw["levels"]):
                    w.writerow([name, kind, ep if ep is not None else "", f"{nl:.2f}", m,
                                f"{arr[j].mean():.6g}", f"{arr[j].std():.6g}", arr.shape[1]])


def plot_shapes(res, runs, path, train_scan, mlem_iters):
    """Rows = test phantoms; columns = noisy sinogram, true image, MLEM, then every model
    (2D-primal runs first, then 3D). Same grey scale per row (0 .. true max)."""
    sh = res.get("shapes")
    if not sh or not sh["recons"]:
        return
    models = [n for g in GROUPS for n, e, _ in runs if group(e) == g and n in sh["recons"]]
    cols = (["Noisy sinogram", "True image"] + (["MLEM"] if "MLEM" in sh["recons"] else []) + models)
    n_rows, n_cols = len(sh["truth"]), len(cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.5 * n_cols, 2.7 * n_rows + 0.6), squeeze=False)
    for r in range(n_rows):
        vmax = max(float(sh["truth"][r].max()), 1e-6)
        for c, col in enumerate(cols):
            ax = axes[r, c]
            if col == "Noisy sinogram":
                ax.imshow(sh["inputs"][r], cmap="bone", aspect="auto")
            elif col == "True image":
                ax.imshow(sh["truth"][r], cmap="bone", vmin=0, vmax=vmax)
            else:
                ax.imshow(sh["recons"][col][r], cmap="bone", vmin=0, vmax=vmax)
                mt = sh["metrics"][col][r]
                ax.text(0.03, 0.03, f"{mt['PSNR']:.1f} dB · {mt['SSIM']:.3f}", transform=ax.transAxes,
                        color="white", fontsize=7.5, va="bottom",
                        bbox=dict(facecolor="black", alpha=0.45, pad=1.5, edgecolor="none"))
            if r == 0:
                title = f"MLEM ({mlem_iters} it.)" if col == "MLEM" else col
                ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_ylabel(f"phantom {r}", fontsize=9)
    fig.suptitle(f"{res['scanner']}: random-shape test phantoms, Poisson noise level {sh['noise']} "
                 f"(central slice; PSNR · SSIM of the volume; models trained on {train_scan})",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_sl_case(res, case_key, runs, path, train_scan, mlem_iters):
    """Top row: true sinogram, input sinogram, true image, MLEM. Then one row per primal group."""
    case = res["sl_cases"].get(case_key)
    if case is None or not case["recons"]:
        return
    truth = res["sl_truth"]
    groups = {g: [n for n, e, _ in runs if group(e) == g and n in case["recons"]] for g in GROUPS}
    groups = {g: ns for g, ns in groups.items() if ns}
    ncols = max([4] + [len(ns) for ns in groups.values()])
    nrows = 1 + len(groups)
    fig = plt.figure(figsize=(3.3 * ncols, 3.6 * nrows))
    gs = GridSpec(nrows, ncols, figure=fig)
    vmax = max(float(truth["image"].max()), 1e-6)
    smax = float(truth["sino"].max())

    def show(ax, data, title, kind="img"):
        if kind == "sino":
            ax.imshow(data, cmap="bone", aspect="auto", vmin=0, vmax=smax)
        else:
            ax.imshow(data, cmap="bone", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([])

    show(fig.add_subplot(gs[0, 0]), truth["sino"], f"True sinogram (plane {res['plane']})", "sino")
    show(fig.add_subplot(gs[0, 1]), case["input"], "Input sinogram", "sino")
    show(fig.add_subplot(gs[0, 2]), truth["image"], "True image (central slice)")
    if "MLEM" in case["recons"]:
        mt = case["metrics"]["MLEM"]
        show(fig.add_subplot(gs[0, 3]), case["recons"]["MLEM"],
             f"MLEM ({mlem_iters} it.)\nPSNR {mt['PSNR']:.1f} dB · SSIM {mt['SSIM']:.3f}")
    first_axes = []
    for r, (g, names) in enumerate(groups.items(), start=1):
        for c, name in enumerate(names):
            ax = fig.add_subplot(gs[r, c])
            mt = case["metrics"][name]
            show(ax, case["recons"][name], f"{name}\nPSNR {mt['PSNR']:.1f} dB · SSIM {mt['SSIM']:.3f}")
            if c == 0:
                first_axes.append(ax)
    fig.suptitle(f"{res['scanner']} Shepp-Logan: {case['title']}  (models trained on {train_scan})",
                 x=0.03, ha="left", fontsize=12)
    fig.tight_layout(rect=(0.03, 0, 1, 0.96))
    row_labels(fig, first_axes, [GROUPS[g] for g in groups])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def print_summary(res):
    sw = res.get("sweep")
    if sw and sw["models"]:
        print(f"\n[{res['scanner']}] noise sweep, mean over all levels:")
        print(f"  {'experiment':28s} {'MSE':>10s} {'PSNR':>7s} {'SSIM':>6s}")
        entries = dict(sw["models"])
        if sw["mlem"] is not None:
            entries["MLEM"] = sw["mlem"]
        for name, r in sorted(entries.items(), key=lambda kv: kv[1]["MSE"].mean()):
            print(f"  {name:28s} {r['MSE'].mean():10.3e} {r['PSNR'].mean():7.2f} {r['SSIM'].mean():6.3f}")
    sh = res.get("shapes")
    if sh and sh["metrics"]:
        print(f"\n[{res['scanner']}] random shapes, noise level {sh['noise']}, mean over {len(sh['truth'])} phantoms:")
        mean = {n: {m: float(np.mean([d[m] for d in v])) for m in ("MSE", "PSNR", "SSIM")}
                for n, v in sh["metrics"].items()}
        for name, mt in sorted(mean.items(), key=lambda kv: kv[1]["MSE"]):
            print(f"  {name:28s} {mt['MSE']:10.3e} {mt['PSNR']:7.2f} {mt['SSIM']:6.3f}")
    for k, case in res.get("sl_cases", {}).items():
        print(f"\n[{res['scanner']}] {k}: {case['title']}")
        for name, mt in sorted(case["metrics"].items(), key=lambda kv: kv[1]["MSE"]):
            print(f"  {name:28s} {mt['MSE']:10.3e} {mt['PSNR']:7.2f} {mt['SSIM']:6.3f}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # parts
    parser.add_argument("--curves", action="store_true", help="loss curves from the logs")
    parser.add_argument("--val_metrics", action="store_true", help="validation PSNR / SSIM from the logs")
    parser.add_argument("--noise_sweep", action="store_true")
    parser.add_argument("--shapes", action="store_true", help="random-shape phantoms (Poisson noise), all models")
    parser.add_argument("--sl", action="store_true", help="Shepp-Logan reconstructions (Poisson noise)")
    parser.add_argument("--sparse", action="store_true", help="Shepp-Logan reconstructions (sampled LORs)")
    parser.add_argument("--replot", action="store_true", help="redraw result figures from the cache only")
    # what to evaluate
    parser.add_argument("--train_scan", default="SmallPET", choices=SCANNERS, help="scanner the models were trained on")
    parser.add_argument("--slab_rings", type=int, default=8, help="rings of MiniPETSlab (training and/or evaluation)")
    parser.add_argument("--scans", nargs="+", default=["MiniPETSlab", "SmallPET", "MiniPET"], choices=SCANNERS,
                        help="scanner geometries to evaluate on")
    parser.add_argument("--weights", default="final", choices=["final", "best"])
    parser.add_argument("--only", nargs="*", default=None, help="run folder names to include")
    # noise sweep
    parser.add_argument("--n_test", type=int, default=20, help="test phantoms (same ones at every noise level)")
    parser.add_argument("--n_noise", type=int, default=12)
    parser.add_argument("--noise_min", type=float, default=0.1)
    parser.add_argument("--noise_max", type=float, default=1.2)
    parser.add_argument("--test_seed", type=int, default=5000, help="differs from train (0) and val (1000)")
    parser.add_argument("--batch", type=int, default=4, help="use 1 for MiniPET on a small GPU")
    parser.add_argument("--no_sweep_mlem", action="store_true", help="skip the MLEM line in the noise sweep")
    # random shapes
    parser.add_argument("--n_shapes", type=int, default=3, help="random-shape phantoms (rows of the figure)")
    parser.add_argument("--shapes_noise", type=float, default=0.5, help="Poisson noise level for --shapes")
    # Shepp-Logan
    parser.add_argument("--sl_noise", type=float, default=0.5, help="Poisson noise level for --sl")
    parser.add_argument("--num_lors", type=float, nargs="+", default=[1e4, 1e5, 2e5], help="sampled LORs for --sparse")
    parser.add_argument("--mlem_iters", type=int, default=30, help="0 disables MLEM")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force_cpu", action="store_true")
    args = parser.parse_args()

    ALL_EVAL = ["noise_sweep", "shapes", "sl", "sparse"]
    log_parts = [p for p in ("curves", "val_metrics") if getattr(args, p)]
    eval_parts = [p for p in ALL_EVAL if getattr(args, p)]
    if not log_parts and not eval_parts:                     # nothing chosen -> everything
        log_parts, eval_parts = ["curves", "val_metrics"], list(ALL_EVAL)
    if args.replot and not eval_parts:
        eval_parts = list(ALL_EVAL)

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

    if args.train_scan == 'SmallPET':
        train_scan = SmallPETScanner(data_device)
    elif args.train_scan == 'MiniPET':
        train_scan = MiniPETScanner(data_device)
    elif args.train_scan == 'MiniPETSlab':
        train_scan = MiniPETSlabScanner(data_device, num_rings=args.slab_rings)
    else:
        print(f"Incorrect scanner {args.train_scan} passed. Defaulting to 'SmallPET'")
        train_scan = SmallPETScanner(data_device)

    root = f"outputs/LPD/{train_scan.tag()}"
    out_dir = os.path.join(root, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    runs = find_runs(root, args.only)
    if not runs:
        sys.exit(f"No experiment folders found in {root}")
    print(f"Found {len(runs)} runs in {root}: {', '.join(n for n, _, _ in runs)}")

    # ---------------- log-based figures (no models needed)
    if log_parts:
        curves = {name: parse_logs(d) for name, _, d in runs}
        for name, c in curves.items():
            if c is None:
                print(f"  {name}: no training epochs found in the logs")
        if "curves" in log_parts:
            plot_curves_per_experiment(curves, runs, os.path.join(out_dir, "loss_curves_per_experiment.png"))
            plot_curves_grid(curves, runs, os.path.join(out_dir, "loss_curves_by_dataset.png"),
                             [("train", "Training data", True), ("val", "Validation data", True),
                              ("sl", "Shepp-Logan phantom", True)], sharey=True)
        if "val_metrics" in log_parts:
            plot_curves_grid(curves, runs, os.path.join(out_dir, "val_psnr_ssim.png"),
                             [("psnr", "Validation PSNR [dB]", False), ("ssim", "Validation SSIM", False)],
                             sharey="col")
        print(f"Saved log-based figures to {out_dir}")

    if not eval_parts:
        sys.exit(0)

    # ---------------- evaluation (or cache)
    train_label = scan_label(args.train_scan, args)
    states = None
    for scan_name in args.scans:
        label = scan_label(scan_name, args)
        cache_path = os.path.join(out_dir, f"cache_{label}.pkl")
        cached = {}
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            if cached.get("data_key") != data_key():
                print(f"[{label}] cache was made with other data settings: ignoring it")
                cached = {}

        if args.replot:
            if not cached:
                print(f"[{label}] no cache at {cache_path}, skipped")
                continue
            res = cached
        else:
            if states is None:
                print(f"Using {device} (projector / data on {data_device}); loading weights")
                states = load_states(runs, args.weights)
            new = evaluate_scanner(scan_name, runs, states, args, device, data_device, eval_parts)
            res = {**cached, **new}                                   # keep parts computed earlier
            if "sl_cases" in cached and "sl_cases" in new:
                res["sl_cases"] = {**cached["sl_cases"], **new["sl_cases"]}
            with open(cache_path, "wb") as f:
                pickle.dump(res, f)

        if "noise_sweep" in eval_parts:
            plot_noise_sweep(res, runs, os.path.join(out_dir, f"noise_sweep_{label}.png"), train_label)
            write_noise_csv(res, os.path.join(out_dir, f"noise_sweep_{label}.csv"))
        if "shapes" in eval_parts:
            plot_shapes(res, runs, os.path.join(out_dir, f"shapes_recon_{label}.png"), train_label, args.mlem_iters)
        for key in res.get("sl_cases", {}):
            if (key == "sl" and "sl" in eval_parts) or (key.startswith("sparse") and "sparse" in eval_parts):
                name = "sl_recon" if key == "sl" else f"sl_{key}"
                plot_sl_case(res, key, runs, os.path.join(out_dir, f"{name}_{label}.png"),
                             train_label, args.mlem_iters)
        print_summary(res)

    print(f"\nSaved figures to {out_dir}")