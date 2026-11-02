"""
Apply the trained LPD models to measured MiniPET data (mouse scan, e.g. sino40min.sino.mnc).

There is no ground truth, so the evaluation is:
  - MLEM on the measured bins as the reference reconstruction (the module gaps are masked out
    of the data term, as in any MLEM on gapped data)
  - data consistency of every reconstruction x on the measured bins:
        rel_resid   ||A x - y|| / ||y||
        deviance    Poisson deviance per bin at the estimated noise level (~1 = fits the data
                    to the noise level, << 1 = fits the noise, >> 1 = does not explain the data)
        bias        least-squares factor a in a * A x ~ y (1 = right overall intensity)
  - optionally a reference image (--img, NIfTI, loaded with Simone's load_miniPET_img):
    MSE / PSNR / SSIM after a least-squares intensity fit (the reference has its own units)

Pipeline
  1. read the MINC sinogram (planes x radial x views), gap mask = exact zeros
  2. estimate the radial centre (s = 0) from the 180 deg wrap symmetry, and the noise level
  3. put the data on the parallelproj MiniPET sinogram (utils/minipet_data.py):
       physical (default)  interpolate the file at every LOR's (s, theta, z); --recentre moves
                           an off-centre animal onto the scanner axis so it fits the FOV
       simone              Simone's resize to the parallelproj shape (for comparison)
  4. MLEM with the gap mask; intensity scale = 99.9th percentile of the MLEM image, so the
     data enters the networks with images ~[0, 1] as in training (--scale to override)
  5. gaps: filled with A x_MLEM (default; the networks never saw gaps) or left at 0 (--gaps zero)
  6. every model trained on --train_scan, rebuilt on the full MiniPET; --scale_factors runs
     them on rescaled inputs as well (tests the sensitivity to the intensity calibration)

Outputs in outputs/LPD/<train scanner>/analysis/mouse_<file>/
    mouse_data_check.png            file vs resampled sinogram, gaps, centre estimate, MLEM
    mouse_recon_{axial,coronal,sagittal}.png   slices through the activity centre (or --mip)
    mouse_panels.png                three-view panels of every method, captions (a), (b), ...
                                    (+ panels/mouse_<name>.png, one per method, for subfigures)
    mouse_scale_sensitivity.png     metrics vs input scale (if several --scale_factors)
    mouse_metrics.csv, mouse_recons.pt (all volumes), cache.pkl (--replot)

Usage (from the project root; put minipet_data.py in utils/)
    python analyze_mouse.py --sino data/sino40min.sino.mnc --train_scan MiniPETSlab --slab_rings 16
    python analyze_mouse.py --sino data/sino40min.sino.mnc --slab_rings 16 --recentre
    python analyze_mouse.py --sino data/sino40min.sino.mnc --slab_rings 16 --scale_factors 0.5 1 2
    python analyze_mouse.py --sino data/sino40min.sino.mnc --slab_rings 16 --img data/mouse.nii --rotate_deg -15
    python analyze_mouse.py --sino data/sino40min.sino.mnc --slab_rings 16 --replot --mip
    python analyze_mouse.py --sino data/sino40min.sino.mnc --slab_rings 16 --replot --clim 1.5 --panel_idx 70 16 80
"""
import argparse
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

from analysis_lpd import GROUPS, MLEM_STYLE, find_runs, group, load_states, row_labels, style, tidy, volume_metrics
from lpd_training import build_model
from utils.minipet_data import (estimate_centre, estimate_noise_level, gap_mask, lor_geometry,
                                object_centre, read_minc_sinogram, resample_to_scanner)
from utils.scanners import Scanner, MiniPETScanner, MiniPETSlabScanner, SmallPETScanner

CACHE_VERSION = 1
VIEWS = {"axial": "W–H (axial)", "coronal": "W–D", "sagittal": "H–D"}


# --------------------------------------------------------------------------- #
# Simone's loaders (kept as written; only used for --resample simone and --img)
# --------------------------------------------------------------------------- #
def load_miniPET_sino_simone(data, shape):
    """Simone's load_miniPET_sino on an already-read (Z, Rf, Vf) array: resize to the
    parallelproj (R, V) and rearrange to (R, V, P)."""
    import torchvision.transforms.functional as TF
    from einops import rearrange
    sino = torch.as_tensor(data)
    sino_resized = TF.resize(sino, [shape[0], shape[1]])
    return rearrange(sino_resized, "a b c -> b c a")


# def load_miniPET_img(device, file_path):
#     """Simone's load_miniPET_img (NIfTI reference image, adjusted to her reconstruction)."""
#     import nibabel as nib
#     import torchvision.transforms.functional as TF
#     from einops import rearrange
#     img = torch.Tensor(nib.load(file_path).get_fdata() / 1000).to(device)
#     img = TF.resize(img, [147, 147])
#     img = TF.rotate(img, angle=-15)
#     center_crop_size = 135
#     img = TF.center_crop(img, output_size=[center_crop_size, center_crop_size])
#     margin = (147 - center_crop_size) // 2
#     img = TF.pad(img, padding=[margin, margin, margin, margin])
#     img = torch.flip(img, [1, 2])
#     return rearrange(img, "a b c -> b a c")


# --------------------------------------------------------------------------- #
# Reconstruction helpers
# --------------------------------------------------------------------------- #
@torch.no_grad()
def mlem_masked(proj, y, mask, n_iter, eps=1e-8):
    """MLEM using only the measured bins (mask): sensitivity A^T m, update A^T(m y / A x)."""
    m = mask.to(y.dtype)
    y = torch.clamp_min(y, 0) * m
    sens = proj.adjoint(m)
    x = torch.ones(tuple(proj.in_shape), device=y.device, dtype=y.dtype)
    for _ in range(n_iter):
        x = x * proj.adjoint(m * y / (proj(x) + eps)) / (sens + eps)
    return x


@torch.no_grad()
def data_consistency(proj, x, y, mask, noise_level, eps=1e-6):
    """Fit of A x to y on the measured bins (see the module docstring)."""
    ax = proj(x.to(y.device).float())
    m = mask
    a, b = ax[m].double(), torch.clamp_min(y[m], 0).double()
    rel = float((a - b).norm() / b.norm().clamp_min(eps))
    bias = float((a * b).sum() / (a * a).sum().clamp_min(eps))
    yc, mu = b / noise_level, a.clamp_min(eps) / noise_level            # counts-equivalent
    dev = 2 * (torch.where(yc > 0, yc * torch.log(yc / mu), torch.zeros_like(yc)) - (yc - mu))
    return {"rel_resid": rel, "deviance": float(dev.mean()), "bias": bias}


def ref_metrics(x, ref):
    """MSE / PSNR / SSIM against the reference after a least-squares intensity fit."""
    x, ref = x.float().cpu(), ref.float().cpu()
    refn = ref / ref.max().clamp_min(1e-12)
    a = float((x * refn).sum() / (x * x).sum().clamp_min(1e-12))
    out = volume_metrics((a * x)[None], refn[None])
    return {f"ref_{k}": float(v[0]) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Slices
# --------------------------------------------------------------------------- #
def centre_of_mass(vol):
    v = np.clip(np.asarray(vol, np.float64), 0, None)
    idx = [np.arange(n) for n in v.shape]
    tot = v.sum() + 1e-12
    return [int(round(float((v.sum(axis=tuple(j for j in range(3) if j != i)) * idx[i]).sum() / tot)))
            for i in range(3)]


def cut(vol, view, com, mip=False):
    """2D image of a (W, D, H) volume; D (scanner axis) vertical in the long views."""
    v = np.asarray(vol, np.float32)
    w, d, h = com
    if view == "axial":
        return v.max(axis=1) if mip else v[:, d, :]
    if view == "coronal":
        return (v.max(axis=2) if mip else v[:, :, h]).T          # D x W
    return (v.max(axis=0) if mip else v[w, :, :])                # D x H


def extent(view, shape, vox):
    W, D, H = shape
    vw, vd, vh = vox
    if view == "axial":
        return (0, H * vh, W * vw, 0)
    if view == "coronal":
        return (0, W * vw, D * vd, 0)
    return (0, H * vh, D * vd, 0)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_data_check(res, path):
    d = res["diag"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    p = d["plane"]
    ax = axes[0, 0]
    ax.imshow(d["file_plane"], cmap="bone", aspect="auto")
    ax.set_title(f"File sinogram, plane {d['file_plane_idx']} (radial × view)", loc="left", fontsize=11)
    ax = axes[0, 1]
    ax.imshow(d["resampled_plane"], cmap="bone", aspect="auto")
    ax.contour((~d["mask_plane"]).astype(float), levels=[0.5], colors="#eb6834", linewidths=0.5)
    ax.set_title(f"On the parallelproj sinogram ({res['resample']}), plane {p}; orange = gaps", loc="left",
                 fontsize=11)
    ax = axes[0, 2]
    ax.imshow(d["filled_plane"], cmap="bone", aspect="auto")
    ax.set_title(f"Network input (gaps: {res['gaps']})", loc="left", fontsize=11)
    ax = axes[1, 0]
    cands, errs = d["centre_curve"]
    ax.plot(cands, errs, color="#2a78d6", linewidth=1.8)
    ax.axvline(res["centre"], color="#eb6834", linestyle="--", linewidth=1.2, label=f"used: {res['centre']:.2f}")
    ax.axvline((d["file_shape"][1] - 1) / 2, color="#52514e", linestyle=":", linewidth=1.2, label="axis middle")
    ax.legend(frameon=False)
    tidy(ax, "radial index of s = 0", "MSE(last view, mirrored first view)", "Radial centre from the 180° wrap")
    vmax = res["vmax"]
    com = res["com"]
    for ax, view in zip(axes[1, 1:], ("axial", "coronal")):
        ax.imshow(cut(res["volumes"]["MLEM"], view, com, res["mip"]), cmap="bone", vmin=0, vmax=vmax,
                  extent=extent(view, res["shape"], res["vox"]))
        ax.set_title(f"MLEM ({res['mlem_iters']} it.), {VIEWS[view]}", loc="left", fontsize=11)
        ax.set_xlabel("mm"); ax.set_ylabel("mm")
    fig.suptitle(f"{res['file']}: scale {res['scale']:.4g}, estimated noise level ≈ {res['noise_level']:.3g} "
                 f"(training 0.1–1.2), {100 * res['gap_fraction']:.1f}% of bins masked",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _title(name, mt, has_ref):
    t = f"{name}\ndev {mt['deviance']:.2f} · resid {mt['rel_resid']:.3f} · bias {mt['bias']:.2f}"
    if has_ref:
        t += f"\nPSNR {mt['ref_PSNR']:.1f} dB · SSIM {mt['ref_SSIM']:.3f}"
    return t


def plot_recons(res, runs, view, path, train_label):
    f = res["main_factor"]
    names = [n for n, _, _ in runs if (n, f) in res["metrics"]]
    groups = {g: [n for n in names if group(dict((r[0], r[1]) for r in runs)[n]) == g] for g in GROUPS}
    groups = {g: ns for g, ns in groups.items() if ns}
    has_ref = res["has_ref"]
    top = ["MLEM"] + (["Reference"] if has_ref else [])
    ncols = max([len(top) + 1] + [len(ns) for ns in groups.values()])
    nrows = 1 + len(groups)
    com, vmax, ext = res["com"], res["vmax"], extent(view, res["shape"], res["vox"])
    aspect = abs(ext[2] - ext[3]) / max(abs(ext[1] - ext[0]), 1e-6)       # image height / width
    row_h = 3.0 * min(max(aspect, 0.45), 1.6) + (1.15 if has_ref else 0.95)
    fig = plt.figure(figsize=(3.0 * ncols, row_h * nrows + 0.5))
    gs = GridSpec(nrows, ncols, figure=fig)

    def show(ax, vol, title, vm=vmax):
        ax.imshow(cut(vol, view, com, res["mip"]), cmap="bone", vmin=0, vmax=vm, extent=ext)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(res["diag"]["filled_plane"], cmap="bone", aspect="auto")
    ax.set_title(f"Network input, plane {res['diag']['plane']}", fontsize=8.5)
    ax.set_xticks([]); ax.set_yticks([])
    show(fig.add_subplot(gs[0, 1]), res["volumes"]["MLEM"], _title(f"MLEM ({res['mlem_iters']} it.)",
                                                                   res["metrics"][("MLEM", 1.0)], has_ref))
    if has_ref:
        ref = res["volumes"]["Reference"]
        show(fig.add_subplot(gs[0, 2]), ref, "Reference image (own units)", float(np.percentile(ref, 99.9)))
    first = []
    for r, (g, ns) in enumerate(groups.items(), start=1):
        for c, name in enumerate(ns):
            ax = fig.add_subplot(gs[r, c])
            show(ax, res["volumes"][(name, f)], _title(name, res["metrics"][(name, f)], has_ref))
            if c == 0:
                first.append(ax)
    what = "maximum-intensity projection" if res["mip"] else f"slice through the activity centre {tuple(com)}"
    fig.suptitle(f"{res['file']} on MiniPET, {VIEWS[view]} {what}; models trained on {train_label}"
                 + (f", input × {f:g}" if f != 1.0 else ""), x=0.02, ha="left", fontsize=11, wrap=True)
    fig.tight_layout(rect=(0.03, 0, 1, 0.96))
    if first:
        row_labels(fig, first, [GROUPS[g] for g in groups])
    fig.savefig(path, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Three-view panels (as in Anton's thesis figures): two slices containing the scanner axis
# and one transaxial slice, shared grey scale, no axes
# --------------------------------------------------------------------------- #
def panel_crop(vol, thresh=0.15, margin=6):
    """In-plane (W, H) bounding box of the activity: the mean over the scanner axis (which
    averages the background noise down, unlike a maximum projection) above the background
    level by thresh x its range."""
    m = np.asarray(vol, np.float32).mean(axis=1)
    floor = float(np.percentile(m, 25))                          # background level
    keep = m - floor > thresh * (float(np.percentile(m, 99.9)) - floor)
    if not keep.any():
        return slice(None), slice(None)
    ws, hs = np.where(keep.any(1))[0], np.where(keep.any(0))[0]
    return (slice(max(ws[0] - margin, 0), ws[-1] + margin + 1),
            slice(max(hs[0] - margin, 0), hs[-1] + margin + 1))


def three_views(vol, idx, crop, vox):
    """-> [(image, aspect)] for: W–D slice at H = h, H–D slice at W = w, W–H slice at plane d.
    idx = (w, d, h); aspect = height / width in mm (each panel keeps its physical shape)."""
    v = np.asarray(vol, np.float32)
    w, d, h = idx
    cw, ch = crop
    vw, vd, vh = vox
    a = v[cw, :, h]                   # rows W, cols D
    b = v[w, :, ch].T                 # rows H, cols D
    c = v[cw, d, ch]                  # rows W, cols H  (transaxial plane)
    return [(a, (a.shape[0] * vw) / (a.shape[1] * vd)),
            (b, (b.shape[0] * vh) / (b.shape[1] * vd)),
            (c, (c.shape[0] * vw) / (c.shape[1] * vh))]


def _draw_three(fig, spec, views, clim, caption=None):
    """Three panels in `spec` with equal display heights; returns the last image."""
    ratios = [1 / asp for _, asp in views]
    rows = 2 if caption else 1
    sub = spec.subgridspec(rows, 3, width_ratios=ratios, height_ratios=[1, 0.13][:rows], wspace=0.03, hspace=0.02)
    im = None
    for k, (img, _) in enumerate(views):
        ax = fig.add_subplot(sub[0, k])
        im = ax.imshow(img, cmap="bone", vmin=0, vmax=clim, aspect="auto", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("white"); sp.set_linewidth(1.2)
    if caption:
        cap = fig.add_subplot(sub[1, :])
        cap.axis("off")
        cap.text(0.5, 0.5, caption, ha="center", va="center", fontsize=12, transform=cap.transAxes)
    return im


def panel_items(res, runs):
    f = res["main_factor"]
    items = [(f"MLEM ({res['mlem_iters']} it.)", "MLEM", res["volumes"]["MLEM"])]
    items += [(name, name, res["volumes"][(name, f)]) for name, _, _ in runs if (name, f) in res["volumes"]]
    return items


def plot_panels(res, runs, out_dir, clim, idx=None, crop=True, cols=2, train_label=""):
    """mouse_panels.png (all methods, captions (a), (b), ...) and panels/<name>.png (one per method)."""
    vox = res["vox"]
    idx = tuple(idx) if idx else tuple(res["com"])
    box = panel_crop(res["volumes"]["MLEM"]) if crop else (slice(None), slice(None))
    w, d, h = idx
    if crop and not (box[0].start <= w < box[0].stop and box[1].start <= h < box[1].stop):
        box = (slice(None), slice(None))                         # chosen slices outside the crop
    items = panel_items(res, runs)
    # height of a three-panel strip for a given width (equal display heights)
    ratios = sum(1 / asp for _, asp in three_views(items[0][2], idx, box, vox))
    cell_w = 6.4
    strip_h = cell_w / ratios

    # ---- one figure per method (thesis subfigures)
    pdir = os.path.join(out_dir, "panels")
    os.makedirs(pdir, exist_ok=True)
    for _, key, vol in items:
        fig = plt.figure(figsize=(cell_w + 0.45, strip_h))
        gs = GridSpec(1, 2, figure=fig, width_ratios=[cell_w, 0.12], wspace=0.04, left=0, right=0.93, top=1, bottom=0)
        im = _draw_three(fig, gs[0, 0], three_views(vol, idx, box, vox), clim)
        fig.colorbar(im, cax=fig.add_subplot(gs[0, 1]))
        fig.savefig(os.path.join(pdir, f"mouse_{key}.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ---- overview grid
    n = len(items)
    cols = max(1, min(cols, n))
    rows = int(np.ceil(n / cols))
    cap_h = 0.4
    fig = plt.figure(figsize=(cols * cell_w + 0.9, rows * (strip_h + cap_h) + 0.5))
    gs = GridSpec(rows, cols + 1, figure=fig, width_ratios=[cell_w] * cols + [0.12],
                  wspace=0.08, hspace=0.12, left=0.01, right=0.95, top=1 - 0.45 / fig.get_figheight(), bottom=0.01)
    im = None
    for i, (label, _, vol) in enumerate(items):
        r, c = divmod(i, cols)
        im = _draw_three(fig, gs[r, c], three_views(vol, idx, box, vox), clim, f"({chr(97 + i)}) {label}")
    fig.colorbar(im, cax=fig.add_subplot(gs[0, cols]))
    fig.suptitle(f"{res['file']}: slices W–D (H = {h}), H–D (W = {w}) and transaxial W–H (plane {d})"
                 + (f"; models trained on {train_label}" if train_label else ""), x=0.01, ha="left", fontsize=11)
    fig.savefig(os.path.join(out_dir, "mouse_panels.png"), dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_scale_sensitivity(res, runs, path):
    factors = res["factors"]
    if len(factors) < 2:
        return
    keys = [("deviance", "Poisson deviance per bin", True), ("rel_resid", "relative residual", False),
            ("bias", "intensity bias a", False)]
    if res["has_ref"]:
        keys += [("ref_PSNR", "PSNR vs reference [dB]", False), ("ref_SSIM", "SSIM vs reference", False)]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.2), squeeze=False)
    for ax, (k, lab, log) in zip(axes[0], keys):
        ax.axhline(res["metrics"][("MLEM", 1.0)][k], label="MLEM", **{**MLEM_STYLE, "marker": None})
        for name, exp, _ in runs:
            if all((name, f) in res["metrics"] for f in factors):
                ax.plot(factors, [res["metrics"][(name, f)][k] for f in factors], label=name, **style(name, exp))
        ax.set_xscale("log")
        if log:
            ax.set_yscale("log")
        tidy(ax, "input scale factor", lab, lab)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_csv(res, path):
    cols = ["rel_resid", "deviance", "bias"] + (["ref_MSE", "ref_PSNR", "ref_SSIM"] if res["has_ref"] else [])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "weights", "epoch", "input_factor"] + cols)
        for (name, f), mt in res["metrics"].items():
            kind, ep = res["info"].get(name, ("", ""))
            w.writerow([name, kind, ep if ep is not None else "", f"{f:g}"] + [f"{mt[c]:.6g}" for c in cols])


def print_summary(res):
    print(f"\n{'method':28s} {'factor':>6s} {'deviance':>9s} {'resid':>7s} {'bias':>6s}"
          + ("  PSNR   SSIM" if res["has_ref"] else ""))
    for (name, f), mt in sorted(res["metrics"].items(), key=lambda kv: (kv[0][1], kv[1]["deviance"])):
        line = f"{name:28s} {f:6g} {mt['deviance']:9.3f} {mt['rel_resid']:7.4f} {mt['bias']:6.3f}"
        if res["has_ref"]:
            line += f" {mt['ref_PSNR']:6.2f} {mt['ref_SSIM']:6.3f}"
        print(line)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sino", required=True, help="MINC sinogram, e.g. data/sino40min.sino.mnc")
    parser.add_argument("--img", default=None, help="optional reference image (NIfTI, Simone's loader)")
    parser.add_argument("--train_scan", default="MiniPETSlab", choices=["SmallPET", "MiniPET", "MiniPETSlab"])
    parser.add_argument("--slab_rings", type=int, default=8, help="rings of the MiniPETSlab the models were trained on")
    parser.add_argument("--weights", default="final", choices=["final", "best"])
    parser.add_argument("--only", nargs="*", default=None, help="run folder names to include")
    # data mapping
    parser.add_argument("--resample", default="physical", choices=["physical", "simone"])
    parser.add_argument("--centre", default="auto", help="radial index of s = 0 in the file, or 'auto'")
    parser.add_argument("--rotate_deg", type=float, default=0.0, help="rotate the object in-plane (orientation only)")
    parser.add_argument("--flip_radial", action="store_true", help="mirror the object in-plane (orientation only)")
    parser.add_argument("--recentre", action="store_true",
                        help="move the activity centre to the scanner axis (if the animal is off-centre)")
    parser.add_argument("--shift_mm", type=float, nargs=2, default=[0.0, 0.0],
                        help="(x0, y0) in the file's frame moved to the scanner axis (instead of --recentre)")
    parser.add_argument("--gaps", default="fill", choices=["fill", "zero"], help="network input in the module gaps")
    parser.add_argument("--scale", default="auto", help="divide the data by this ('auto': MLEM 99.9th pct -> target_max)")
    parser.add_argument("--target_max", type=float, default=1.0, help="image value of the MLEM 99.9th percentile")
    parser.add_argument("--scale_factors", type=float, nargs="+", default=[1.0],
                        help="extra input scalings to test calibration sensitivity, e.g. 0.5 1 2")
    parser.add_argument("--mlem_iters", type=int, default=50)
    # display
    parser.add_argument("--mip", action="store_true", help="maximum-intensity projections instead of slices")
    parser.add_argument("--vmax", type=float, default=1.0, help="display max, × MLEM 99.9th percentile")
    parser.add_argument("--clim", type=float, default=None,
                        help="grey-scale max of the three-view panels (default: --vmax × MLEM 99.9th pct; Anton used 1.5)")
    parser.add_argument("--panel_idx", type=int, nargs=3, default=None, metavar=("W", "D", "H"),
                        help="voxel indices of the three slices (default: activity centre of MLEM)")
    parser.add_argument("--no_crop", action="store_true", help="show the full in-plane FOV in the panels")
    parser.add_argument("--panel_cols", type=int, default=2, help="columns of mouse_panels.png")
    parser.add_argument("--replot", action="store_true", help="redraw the figures from the cache")
    parser.add_argument("--force_cpu", action="store_true")
    args = parser.parse_args()

    logger.remove(); logger.add(sys.stderr, level="WARNING")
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

    train_label = f"{args.train_scan}{args.slab_rings}" if args.train_scan == "MiniPETSlab" else args.train_scan
    root = f"outputs/LPD/{train_scan.tag()}"
    runs = find_runs(root, args.only)
    if not runs:
        sys.exit(f"No experiment folders found in {root} (check --train_scan / --slab_rings)")
    file_tag = os.path.basename(args.sino).split(".")[0]
    out_dir = os.path.join(root, "analysis", f"mouse_{file_tag}")
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, "cache.pkl")
    print(f"Found {len(runs)} runs in {root}: {', '.join(n for n, _, _ in runs)}")

    if args.replot:
        with open(cache_path, "rb") as fh:
            res = pickle.load(fh)
        res["mip"] = args.mip
    else:
        # ---------------- scanner + data
        scan = MiniPETScanner(data_device)
        proj = scan.proj
        R, V, P = (int(n) for n in proj.out_shape)
        vox = [float(v) for v in scan.VOXEL_SIZE]
        data, finfo = read_minc_sinogram(args.sino)
        valid = gap_mask(data, finfo["quant_step"])
        Z, Rf, Vf = data.shape
        print(f"File {args.sino}: {Z} planes x {Rf} radial ({finfo['r_step']:.3f} mm) x {Vf} views "
              f"({finfo['v_step']:.2f} deg); values {data.min():.3g}..{data.max():.3g}, "
              f"{100 * (1 - valid.mean()):.1f}% zeros (gaps / outside FOV)")
        print(f"Scanner MiniPET: sinogram {R} x {V} x {P}, image {tuple(proj.in_shape)}, voxel {vox} mm")

        if args.centre == "auto":
            centre, curve = estimate_centre(data, valid)
        else:
            centre, curve = float(args.centre), estimate_centre(data, valid)[1]
        print(f"Radial centre (s = 0) at file index {centre:.2f} (axis middle {(Rf - 1) / 2:.1f})")
        noise_file = estimate_noise_level(data, valid)
        ox, oy, half = object_centre(data, valid, centre, finfo)
        shift = (ox, oy) if args.recentre else tuple(args.shift_mm)
        print(f"Activity centre ({ox:.1f}, {oy:.1f}) mm from the scanner axis, half-width ≈ {half:.1f} mm; "
              f"moved to the centre: ({shift[0]:.1f}, {shift[1]:.1f}) mm")

        if args.resample == "physical":
            xs, xe = scan.lor_desc.get_lor_coordinates()
            theta, s, z, ginfo = lor_geometry(torch.as_tensor(xs).cpu().numpy(), torch.as_tensor(xe).cpu().numpy())
            print(f"LOR geometry: axial axis {ginfo['axial_axis']}, plane pitch {ginfo['plane_pitch_mm']:.3f} mm "
                  f"(file {finfo['z_step']:.3f}), s range {ginfo['s_range_mm'][0]:.1f}..{ginfo['s_range_mm'][1]:.1f} mm "
                  f"(file {-centre * finfo['r_step']:.1f}..{(Rf - 1 - centre) * finfo['r_step']:.1f} mm)")
            if ginfo["max_axial_extent_mm"] > 1e-3:
                print("  note: the scanner has oblique planes; they are mapped to the file plane at their axial centre")
            if abs(ginfo["plane_pitch_mm"] - finfo["z_step"]) > 0.02 * finfo["z_step"]:
                print("  WARNING: plane pitch differs from the file; planes are interpolated in z")
            s_max = min(-ginfo["s_range_mm"][0], ginfo["s_range_mm"][1])
            reach = half + float(np.hypot(ox - shift[0], oy - shift[1]))
            if reach > s_max:
                print(f"  WARNING: activity reaches {reach:.1f} mm from the centre but the parallelproj sinogram "
                      f"covers |s| <= {s_max:.1f} mm: parts of the object are truncated"
                      + ("" if args.recentre else "; try --recentre"))
            sino_np, mask_np = resample_to_scanner(data, valid, finfo, theta, s, z, centre,
                                                   args.rotate_deg, args.flip_radial, shift)
            y = torch.from_numpy(sino_np).to(data_device)
            mask = torch.from_numpy(mask_np).to(data_device)
        else:
            if Z != P:
                sys.exit(f"--resample simone needs {P} planes in the file, found {Z}")
            if args.recentre or any(args.shift_mm):
                print("  note: --recentre / --shift_mm only apply to --resample physical")
            y = load_miniPET_sino_simone(data, (R, V)).float().to(data_device)
            mask = (load_miniPET_sino_simone(valid.astype(np.float32), (R, V)) > 0.999).to(data_device)
            y = y * mask
        if tuple(y.shape) != (R, V, P):
            sys.exit(f"resampled sinogram {tuple(y.shape)} != scanner sinogram {(R, V, P)}")
        gap_fraction = 1 - float(mask.float().mean())
        y = torch.clamp_min(y, 0)

        # ---------------- MLEM and intensity scale
        print(f"MLEM ({args.mlem_iters} it., gaps masked)...")
        x_mlem = mlem_masked(proj, y, mask, args.mlem_iters)
        q = float(np.percentile(x_mlem.float().cpu().numpy(), 99.9))
        scale = q / args.target_max if args.scale == "auto" else float(args.scale)
        y, x_mlem = y / scale, x_mlem / scale
        noise_level = noise_file / scale
        print(f"Intensity scale {scale:.4g}: MLEM 99.9th pct -> {q / scale:.3f}; estimated noise level "
              f"≈ {noise_level:.3g} (training range 0.1–1.2; resampling smooths the noise a little)")
        if not 0.05 <= noise_level <= 1.5:
            print("  note: outside the training noise range; try --scale_factors to see the effect")

        net_in = y + (~mask).to(y.dtype) * proj(x_mlem) if args.gaps == "fill" else y * mask

        ref = None
        # if args.img:
        #     ref = load_miniPET_img(torch.device("cpu"), args.img).float()
        #     if tuple(ref.shape) != tuple(proj.in_shape):
        #         print(f"  reference {tuple(ref.shape)} resampled to {tuple(proj.in_shape)}")
        #         ref = torch.nn.functional.interpolate(ref[None, None], size=tuple(proj.in_shape),
        #                                               mode="trilinear", align_corners=False)[0, 0]

        # ---------------- evaluation
        factors = sorted(set(args.scale_factors))
        main_factor = 1.0 if 1.0 in factors else factors[0]
        metrics, volumes = {}, {}

        def evaluate(key, vol):
            mt = data_consistency(proj, vol.to(data_device), y, mask, noise_level)
            if ref is not None:
                mt.update(ref_metrics(vol, ref))
            metrics[key] = mt

        evaluate(("MLEM", 1.0), x_mlem)
        volumes["MLEM"] = x_mlem.float().cpu().numpy()
        if ref is not None:
            volumes["Reference"] = ref.numpy()

        norm_value = float(proj.norm(xp, str(data_device))) ** 2
        states = load_states(runs, args.weights)
        for name, exp, _ in runs:
            if name not in states:
                continue
            model = None
            try:
                model = build_model(exp, scan, norm_value, device)
                model.load_state_dict(states[name]["state"], strict=True)
                model.eval()
                with torch.no_grad():
                    for f in factors:
                        out = model((f * net_in)[None, None].to(device).float()).float()[0] / f
                        evaluate((name, f), out)
                        volumes[(name, f)] = out.cpu().numpy()
                print(f"  {name}: done")
            except Exception as e:
                print(f"  {name}: FAILED ({type(e).__name__}: {str(e).splitlines()[0][:150]})")
            finally:
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps":
                    torch.mps.empty_cache()

        # ---------------- diagnostics for the figures
        p_mid = P // 2
        com = centre_of_mass(volumes["MLEM"])
        res = dict(
            version=CACHE_VERSION, file=os.path.basename(args.sino), resample=args.resample, gaps=args.gaps,
            centre=centre, shift=shift, scale=scale, noise_level=noise_level, gap_fraction=gap_fraction,
            mlem_iters=args.mlem_iters, factors=factors, main_factor=main_factor, has_ref=ref is not None,
            shape=tuple(int(n) for n in proj.in_shape), vox=vox, com=com, mip=args.mip,
            vmax=args.vmax * float(np.percentile(volumes["MLEM"], 99.9)),
            info={n: (s["kind"], s["epoch"]) for n, s in states.items()},
            metrics=metrics, volumes=volumes,
            diag=dict(plane=p_mid, file_plane_idx=Z // 2, file_plane=data[Z // 2], file_shape=data.shape,
                      resampled_plane=(y[:, :, p_mid]).cpu().numpy(), mask_plane=mask[:, :, p_mid].cpu().numpy(),
                      filled_plane=net_in[:, :, p_mid].cpu().numpy(), centre_curve=curve),
        )
        with open(cache_path, "wb") as fh:
            pickle.dump(res, fh)
        torch.save({str(k): torch.from_numpy(np.asarray(v)) for k, v in volumes.items()},
                   os.path.join(out_dir, "mouse_recons.pt"))

    # ---------------- figures
    suffix = "_mip" if res["mip"] else ""
    plot_data_check(res, os.path.join(out_dir, f"mouse_data_check{suffix}.png"))
    for view in VIEWS:
        plot_recons(res, runs, view, os.path.join(out_dir, f"mouse_recon_{view}{suffix}.png"), train_label)
    plot_panels(res, runs, out_dir, args.clim if args.clim else res["vmax"], args.panel_idx,
                not args.no_crop, args.panel_cols, train_label)
    plot_scale_sensitivity(res, runs, os.path.join(out_dir, "mouse_scale_sensitivity.png"))
    write_csv(res, os.path.join(out_dir, "mouse_metrics.csv"))
    print_summary(res)
    print(f"\nSaved figures to {out_dir}")