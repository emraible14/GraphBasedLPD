"""
Mouse data: the 40 min and 60 min sinograms reconstructed by MLEM and every trained LPD model,
compared with the reference image (GT.mnc). Loading follows Simone's chapter_results_1.ipynb:

    sinogram  nibabel -> torchvision resize to (111 radial, 210 views) -> (R, V, P)   [load_miniPET_sino]
    image     GT.mnc / 1000, resized to 147 x 147, rotated, cropped, flipped -> (W, D, H)   [load_miniPET_img]

Figure (one per weight kind): rows = GT / MLEM / every model, columns = 40 min and 60 min, slice
--slice (default 17), grey scale (0, --clim). MSE / PSNR / SSIM to the GT (over the reconstructed
planes) above every reconstruction.

Count level
    The 60 min sinogram has 1.5x the counts of the 40 min one. By default (--time_norm) every
    sinogram is scaled by 40 / minutes, so both are in the units of the 40 min frame (the one the
    GT and Simone's grey scale match) and only the noise differs: 60 min = less noise. The minutes
    are read from the file name (sino<minutes>min...). --no_time_norm uses the raw counts.

MLEM (--mlem_iters)
    auto (default): for each sinogram, the iteration count (up to --mlem_max_iters) with the
    lowest MSE to the GT over the reconstructed planes, as in analysis_lpd.py. Uses the GT, so it
    is a best-case (oracle) MLEM. A number = that fixed count; 0 = no MLEM row.

--train_scan selects which trained models are used:
    MiniPET      models trained on the full 35-ring MiniPET: the whole sinogram is reconstructed
                 and slice --slice is shown directly (Simone's setting)
    MiniPETSlab  models trained on a --slab_rings slab: the sinogram is cut to the slab of planes
                 centred on the plotted slice and only that slab is reconstructed (and compared)

Usage (from the project root; the three .mnc files in data/):
    python mouse_slice.py --train_scan MiniPET
    python mouse_slice.py --train_scan MiniPET --seed 100 --weights best
    python mouse_slice.py --train_scan MiniPET --fill_gaps            # gaps masked + filled
    python mouse_slice.py --train_scan MiniPETSlab --slab_rings 12

Outputs in outputs/LPD/<scanner>/analysis/mouse/
    mouse_slice<slice>_<label>_<weights>_s<seed>.png   the comparison figure
    mouse_mlem_iterations_<label>.png                  MLEM MSE vs iteration (auto only)
    mouse_metrics_<label>_<weights>.csv                MSE / PSNR / SSIM, ratio of mean intensity to GT
    mouse_<label>_volumes.npz                          the reconstructed volumes
"""
import argparse
import csv
import os
import re
import sys
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import array_api_compat.torch as xp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torchvision.transforms.functional as TF
from einops import rearrange
from loguru import logger

sys.path.append(os.getcwd())

from analysis_lpd import (all_seeds, display, find_runs, group_models, load_states, metric_text, plot_order,
                          set_labels, volume_metrics)
from lpd_training import build_model
from utils.scanners import MiniPETScanner, MiniPETSlabScanner

REF_MINUTES = 40          # --time_norm scales every sinogram to the counts of a 40 min frame


# --------------------------------------------------------------------------- #
# Simone's loaders (utils/data.py), unchanged
# --------------------------------------------------------------------------- #
def load_miniPET_sino(device, file_path):
    sino = torch.Tensor(nib.load(file_path).get_fdata()).to(device)
    sino_resized = TF.resize(sino, [111, 210])
    return rearrange(sino_resized, "a b c -> b c a")                     # (R, V, P)


def load_miniPET_img(device, file_path):
    img = torch.Tensor(nib.load(file_path).get_fdata() / 1000).to(device)
    img = TF.resize(img, [147, 147])
    img = TF.rotate(img, angle=-15)
    center_crop_size = 135
    img = TF.center_crop(img, output_size=[center_crop_size, center_crop_size])
    margin = (147 - center_crop_size) // 2
    img = TF.pad(img, padding=[margin, margin, margin, margin])
    img = torch.flip(img, [1, 2])
    return rearrange(img, "a b c -> b a c")                              # (W, D, H)


def load_gap_mask(device, file_path, shape_rv, zero_tol=1e-3, min_plane_fraction=0.5):
    """True = measured bin, False = detector-module gap / outside the FOV, resized like the
    sinogram. The gaps are stored as (near) zero and have the same pattern in every plane."""
    data = np.asarray(nib.load(file_path).get_fdata())                     # (planes, radial, views)
    gap2d = (np.abs(data) <= zero_tol).mean(axis=0) >= min_plane_fraction   # (radial, views)
    valid = torch.as_tensor(np.broadcast_to(~gap2d, data.shape).copy(), dtype=torch.float32, device=device)
    valid = rearrange(TF.resize(valid, list(shape_rv)), "a b c -> b c a")   # same resize as the sinogram
    return valid > 0.999                                                    # partly-gap bins count as gaps


def minutes_of(path):
    """Frame length from the file name, e.g. sino40min.sino.mnc -> 40."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*min", os.path.basename(path))
    return float(m.group(1)) if m else None


# --------------------------------------------------------------------------- #
# MLEM (gap mask optional) with the iteration count chosen against the GT
# --------------------------------------------------------------------------- #
@torch.no_grad()
def mlem_sweep(proj, y, n_iter, mask=None, gt=None, planes=None, eps=1e-8):
    """MLEM on the sinogram; x_0 = 1. mask (bool, like y): use only the measured bins.
    With gt (W, D, H): MSE to gt over the reconstructed planes after every iteration, and the
    reconstruction with the lowest MSE is returned. Returns (image, best count, MSE curve)."""
    y = torch.clamp_min(y, 0).float()
    m = torch.ones_like(y) if mask is None else mask.float()
    sens = proj.adjoint(m)
    x = torch.ones(tuple(proj.in_shape), device=y.device, dtype=y.dtype)
    best, best_k, best_mse, curve = x, n_iter, float("inf"), []
    for k in range(1, n_iter + 1):
        x = x * proj.adjoint(m * y / (proj(x) + eps)) / (sens + eps)
        if gt is not None:
            mse = float(((x - gt) ** 2).mean())
            curve.append(mse)
            if mse < best_mse:
                best, best_k, best_mse = x.clone(), k, mse
    return (best, best_k, curve) if gt is not None else (x, n_iter, curve)


def metrics_to_gt(vol, gt):
    """MSE / PSNR / SSIM over the reconstructed planes and the ratio of mean intensities (recon / GT)."""
    if gt is None:
        return None
    mt = {k: float(v[0]) for k, v in volume_metrics(vol[None].float().cpu(), gt[None].float().cpu()).items()}
    mt["ratio"] = float(vol.float().mean() / gt.float().mean())
    return mt


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def plot_comparison(gt_slice, rows, frames, path, clim, title):
    """rows: [(label, {frame: (slice, metrics)})]; frames: column labels. GT in the first row."""
    ncols = len(frames)
    nrows = len(rows) + (gt_slice is not None)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.9 * ncols + 1.2, 3.25 * nrows), squeeze=False)

    def show(ax, img, text):
        ax.imshow(img, cmap="bone", vmin=0, vmax=clim)
        ax.set_title(text, fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    r0 = 0
    if gt_slice is not None:
        show(axes[0, 0], gt_slice, "Ground truth")
        axes[0, 0].set_ylabel("GT", fontsize=10)
        for c in range(1, ncols):
            axes[0, c].axis("off")
        r0 = 1
    for r, (label, per_frame) in enumerate(rows, start=r0):
        for c, fr in enumerate(frames):
            img, mt, extra = per_frame.get(fr, (None, None, ""))
            if img is None:
                axes[r, c].axis("off")
                continue
            head = f"{fr}{extra}" + (f"\n{metric_text(mt)}" if mt else "")
            show(axes[r, c], img, head)
        axes[r, 0].set_ylabel(label, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sinos", nargs="+", default=["data/sino40min.sino.mnc", "data/sino60min.sino.mnc"],
                   help="sinograms to reconstruct (one column each)")
    p.add_argument("--img", default="data/GT.mnc", help="reference image (skipped if the file is missing)")
    p.add_argument("--train_scan", default="MiniPET", choices=["MiniPET", "MiniPETSlab"],
                   help="scanner the models were trained on")
    p.add_argument("--slab_rings", type=int, default=12, help="rings of the MiniPETSlab (MiniPETSlab only)")
    p.add_argument("--slice", type=int, default=17, help="slice of the full 35-ring volume to show")
    p.add_argument("--weights", nargs="+", default=["final"], choices=["final", "best"])
    p.add_argument("--seeds", "--seed", dest="seeds", type=int, nargs="+", default=None,
                   help="training seed(s); one figure per seed (default: all seeds found)")
    p.add_argument("--only", nargs="*", default=None, help="models: folder names or names without _s<seed>")
    p.add_argument("--mlem_iters", default="auto",
                   help="'auto' (default): count with the lowest MSE to the GT, per sinogram; "
                        "a number: that fixed count; 0 = no MLEM row")
    p.add_argument("--mlem_max_iters", type=int, default=100, help="auto: largest iteration count tried")
    p.add_argument("--time_norm", action=argparse.BooleanOptionalAction, default=True,
                   help=f"scale each sinogram to the counts of a {REF_MINUTES} min frame (default on)")
    p.add_argument("--clim", type=float, default=1.5, help="grey-scale max (Simone: 1.5 for the mouse)")
    p.add_argument("--fill_gaps", action="store_true",
                   help="mask the detector-module gaps in MLEM and fill them with A x_MLEM for the "
                        "networks (default: Simone's pipeline, gaps passed in as zeros)")
    p.add_argument("--title", action="store_true", help="figure title (scanner, weights, seed)")
    args = p.parse_args()
    if args.mlem_iters != "auto":
        args.mlem_iters = int(args.mlem_iters)

    logger.remove(); logger.add(sys.stderr, level="WARNING")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- scanner and slab
    if args.train_scan == "MiniPET":
        scan = MiniPETScanner(device)
        k_planes, label = None, "full"
    else:
        scan = MiniPETSlabScanner(device, num_rings=args.slab_rings)
        k_planes, label = args.slab_rings, f"slab{args.slab_rings}"

    # ---------------- sinograms: one column per file
    frames, inputs = [], {}                 # frame label -> dict(sino, mask, scale)
    start = None
    for path in args.sinos:
        if not os.path.exists(path):
            sys.exit(f"No sinogram at {path}")
        full = load_miniPET_sino(device, path)                               # (111, 210, 35)
        n_planes = full.shape[2]
        k = n_planes if k_planes is None else k_planes
        start = 0 if k_planes is None else min(max(args.slice - k // 2, 0), n_planes - k)
        sino = full[:, :, start:start + k].contiguous()
        if tuple(sino.shape) != tuple(scan.proj.out_shape):
            sys.exit(f"{path}: sinogram {tuple(sino.shape)} != scanner sinogram {tuple(scan.proj.out_shape)}")
        mins = minutes_of(path)
        scale = REF_MINUTES / mins if (args.time_norm and mins) else 1.0
        if args.time_norm and not mins:
            print(f"WARNING: no '<minutes>min' in {path}; not scaled")
        mask = None
        if args.fill_gaps:
            mask = load_gap_mask(device, path, full.shape[:2])[:, :, start:start + k].contiguous()
        fr = f"{mins:g} min" if mins else os.path.basename(path)
        frames.append(fr)
        inputs[fr] = dict(sino=sino * scale, mask=mask, scale=scale)
        print(f"{fr}: {path}, total counts {float(full.clamp_min(0).sum()):.4g}"
              + (f", scaled by {scale:.3f} to {REF_MINUTES} min" if scale != 1 else "")
              + (f"; gaps: {100 * (1 - float(mask.float().mean())):.1f}% of bins" if mask is not None else ""))
    k = sino.shape[2]
    s = args.slice - start                                                  # plotted slice in the reconstruction
    print(f"Planes {start}..{start + k - 1} reconstructed; slice {args.slice} = reconstructed slice {s}")

    root = f"outputs/LPD/{scan.tag()}"
    out_dir = os.path.join(root, "analysis", "mouse")
    os.makedirs(out_dir, exist_ok=True)

    gt = gt_slice = None
    if args.img and os.path.exists(args.img):
        gt_full = load_miniPET_img(device, args.img)                        # (W, 35, H)
        gt = gt_full[:, start:start + k, :].contiguous()
        gt_slice = gt_full[:, args.slice, :].cpu().numpy()
    else:
        print(f"No reference image at {args.img}: no GT panel and no metrics")
    mlem_auto = args.mlem_iters == "auto"
    if mlem_auto and gt is None:
        sys.exit("--mlem_iters auto needs the GT (--img); give a number instead")

    # ---------------- MLEM per sinogram (also the gap filler for the networks)
    mlem_row, curves, volumes = {}, {}, {}
    for fr in frames:
        d = inputs[fr]
        d["net_in"] = d["sino"]
        if args.mlem_iters == 0 and not args.fill_gaps:
            continue
        n = args.mlem_max_iters if mlem_auto else max(int(args.mlem_iters), 30 if args.fill_gaps else 0)
        rec, it, curve = mlem_sweep(scan.proj, d["sino"], n, d["mask"], gt if mlem_auto else None)
        if not mlem_auto and args.mlem_iters and args.mlem_iters != n:   # fixed count < 30 with --fill_gaps
            rec, it, _ = mlem_sweep(scan.proj, d["sino"], int(args.mlem_iters), d["mask"])
        curves[fr] = (curve, it)
        if args.mlem_iters != 0:
            mt = metrics_to_gt(rec, gt)
            mlem_row[fr] = (rec[:, s, :].cpu().numpy(), mt, f", {it} it.")
            volumes[f"MLEM_{fr.replace(' ', '')}"] = rec.cpu().numpy()
            print(f"MLEM {fr}: {it} iterations" + (f"; MSE {mt['MSE']:.3e}, PSNR {mt['PSNR']:.2f}, "
                                                   f"SSIM {mt['SSIM']:.3f}, mean / GT {mt['ratio']:.2f}" if mt else ""))
        if d["mask"] is not None:                                            # complete, consistent input
            d["net_in"] = torch.where(d["mask"], d["sino"].clamp_min(0), scan.proj(rec))

    if mlem_auto and curves:
        fig, ax = plt.subplots(figsize=(4.6, 3.3))
        for fr, (curve, it) in curves.items():
            line, = ax.plot(range(1, len(curve) + 1), curve, label=f"{fr} (best {it} it.)")
            ax.plot(it, curve[it - 1], "o", color=line.get_color())
        ax.set_xlabel("MLEM iteration"); ax.set_ylabel("MSE to GT"); ax.set_yscale("log")
        ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"mouse_mlem_iterations_{label}.png"), dpi=200)
        plt.close(fig)

    # ---------------- every trained model
    runs = find_runs(root, args.only, None if args.seeds is None else set(args.seeds))
    if not runs:
        sys.exit(f"No runs found in {root}" + (f" for seeds {args.seeds}" if args.seeds else ""))
    models = plot_order(group_models(runs))
    set_labels(models)
    seeds = all_seeds(models)
    norm_value = float(scan.proj.norm(xp, str(device))) ** 2

    for kind in args.weights:
        states = load_states(runs, kind)
        per_seed = {seed: [] for seed in seeds}                             # seed -> [(label, {frame: ...})]
        rows_csv = [("MLEM", "", fr, mlem_row[fr][1], mlem_row[fr][2].strip(", ")) for fr in mlem_row]
        for m in models:
            for seed, folder, _ in m["members"]:
                if folder not in states:
                    print(f"  {folder}: no {kind} weights, skipped")
                    continue
                model = build_model(m["exp"], scan, norm_value, device)
                model.load_state_dict(states[folder]["state"], strict=True)
                model.eval()
                cells = {}
                with torch.no_grad():
                    for fr in frames:
                        out = model(inputs[fr]["net_in"][None, None].float())[0]  # (W, k, H)
                        mt = metrics_to_gt(out, gt)
                        cells[fr] = (out[:, s, :].cpu().numpy(), mt, "")
                        volumes[f"{folder}_{kind}_{fr.replace(' ', '')}"] = out.cpu().numpy()
                        rows_csv.append((display(m["key"], m["exp"]), seed, fr, mt, folder))
                per_seed[seed].append((display(m["key"], m["exp"]), cells))
                print(f"  {folder} ({kind}): done")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        for seed, rows in per_seed.items():
            if not rows:
                continue
            all_rows = ([("MLEM", mlem_row)] if mlem_row else []) + rows
            stag = "noseed" if seed is None else f"s{seed}"
            title = (f"MiniPET mouse, slice {args.slice}: {label}, {kind} weights, seed {seed}"
                     if args.title else None)
            plot_comparison(gt_slice, all_rows, frames,
                            os.path.join(out_dir, f"mouse_slice{args.slice}_{label}"
                                         f"{'_filled' if args.fill_gaps else ''}_{kind}_{stag}.png"),
                            args.clim, title)

        if gt is not None:
            csv_path = os.path.join(out_dir, f"mouse_metrics_{label}{'_filled' if args.fill_gaps else ''}_{kind}.csv")
            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model", "seed", "frame", "MSE", "PSNR", "SSIM", "mean_ratio_to_GT", "run"])
                for name, seed, fr, mt, run in rows_csv:
                    w.writerow([name, seed, fr, f"{mt['MSE']:.6g}", f"{mt['PSNR']:.4f}", f"{mt['SSIM']:.4f}",
                                f"{mt['ratio']:.4f}", run])
            print(f"Saved {csv_path}")

    np.savez(os.path.join(out_dir, f"mouse_{label}{'_filled' if args.fill_gaps else ''}_volumes.npz"), **volumes)
    print(f"Saved results to {out_dir}")