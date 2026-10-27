"""
Pre-training checks for the physical-units data pipeline (blur in mm, phantoms in an mm cube,
pooled dataset). Prints PASS / FAIL per check and saves check_data.png.

Checks
  1. Blur PSF: a single voxel blurred with blur_mm has the same width (sigma, in mm) along W, D
     and H, on every scanner, and keeps its total intensity.
  2. Same phantom on both scanners: RandomEllipsoids (fixed, same seed and index) on SmallPET and
     MiniPET should show the same physical object -> the MiniPET slice, averaged down to the
     SmallPET grid, correlates strongly with the SmallPET slice.
  3. Same Shepp-Logan on both scanners (same test).
  4. Pooled dataset = RandomEllipsoids: pool phantom i (no augmentation, fixed=True) gives the
     identical blurred image and clean sinogram as RandomEllipsoids index i.
  5. Pooled dataset determinism: same (epoch, index) -> same sample; another epoch -> a new one.
  6. Info: counts per LOR at noise level 1 on each scanner (for the optional noise-matching question).

Usage (from the project root, next to lpd_training.py)
-----
    python check_data.py
    python check_data.py --index 3 --seed 0
"""
import argparse
import os
import sys
import tempfile
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.getcwd())

from lpd_training import BLUR_SIGMA_MM, NOISE_INTERVAL, PHANTOM_BOX_MM
from utils.dataset import RandomEllipsoids
from utils.pooled_dataset import PooledEllipsoids, load_or_make_pool
from utils.scanners import MiniPETScanner, SmallPETScanner
from utils.training_utils import blur_mm, get_shepp_logan_sino

RESULTS = []


def report(name, ok, detail):
    RESULTS.append((name, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def central(img):
    img = img.detach().float().cpu()
    return img[:, img.shape[1] // 2, :].numpy()                 # (W, H) at the central slice


def to_grid(slice_hi, shape_lo):
    """Area-average a fine 2D slice down to a coarser grid (same physical extent)."""
    x = torch.as_tensor(slice_hi)[None, None]
    return F.interpolate(x, size=shape_lo, mode="area")[0, 0].numpy()


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def extent(scan):
    vw, _, vh = [float(v) for v in scan.VOXEL_SIZE]
    W, _, H = scan.IMG_SHAPE
    return (-H * vh / 2, H * vh / 2, W * vw / 2, -W * vw / 2)   # imshow extent in mm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--index", type=int, default=0, help="phantom index used for the comparisons")
    parser.add_argument("--min_corr", type=float, default=0.85, help="pass threshold for checks 2-3")
    parser.add_argument("--out", default="check_data.png")
    args = parser.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Data device: {device} | blur sigma {BLUR_SIGMA_MM} mm | phantom box {PHANTOM_BOX_MM} mm\n")
    scans = {"SmallPET": SmallPETScanner(device), "MiniPET": MiniPETScanner(device)}

    fig, axes = plt.subplots(3, 3, figsize=(13, 12.5))

    # ------------------------------------------------------------------ 1. blur PSF
    print("1. Blur point-spread function")
    for col, (name, scan) in enumerate(scans.items()):
        vox = [float(v) for v in scan.VOXEL_SIZE]
        W, D, H = scan.IMG_SHAPE
        delta = torch.zeros((W, D, H), device=device)
        c = (W // 2, D // 2, H // 2)
        delta[c] = 1.0
        psf = blur_mm(delta, vox, BLUR_SIGMA_MM).cpu().numpy()
        widths = []
        ax = axes[2, col]
        for axis, label in enumerate("WDH"):
            prof = psf.sum(axis=tuple(a for a in range(3) if a != axis))
            x = (np.arange(prof.size) - c[axis]) * vox[axis]
            sd = float(np.sqrt((prof * x ** 2).sum() / prof.sum()))
            widths.append(sd)
            ax.plot(x, prof / prof.max(), marker="o", markersize=3, label=f"{label} ({vox[axis]:.2f} mm vox): σ={sd:.2f} mm")
        ok = all(abs(w - BLUR_SIGMA_MM) / BLUR_SIGMA_MM < 0.08 for w in widths) and abs(psf.sum() - 1) < 1e-3
        report(f"{name} PSF", ok, f"sigma W/D/H = {widths[0]:.2f} / {widths[1]:.2f} / {widths[2]:.2f} mm "
                                  f"(target {BLUR_SIGMA_MM}), total {psf.sum():.4f}")
        ax.set_xlim(-4 * BLUR_SIGMA_MM, 4 * BLUR_SIGMA_MM)
        ax.set_title(f"{name}: blurred single voxel", loc="left", fontsize=11)
        ax.set_xlabel("distance [mm]"); ax.set_ylabel("normalised profile")
        ax.grid(True, color="#d9d8d4", linewidth=0.6); ax.legend(frameon=False, fontsize=8)
    axes[2, 2].axis("off")

    # ------------------------------------------------------------------ 2. same random phantom
    print("\n2. Same random phantom on both scanners")
    imgs, sinos = {}, {}
    for name, scan in scans.items():
        ds = RandomEllipsoids(device, projector=scan.proj, n_imgs=args.index + 1, noise_interval=NOISE_INTERVAL,
                              phantom_box_mm=PHANTOM_BOX_MM, blur_sigma_mm=BLUR_SIGMA_MM,
                              seed=args.seed, fixed=True)
        _, sino, img = ds[args.index]
        imgs[name], sinos[name] = img, sino
    lo, hi = central(imgs["SmallPET"]), central(imgs["MiniPET"])
    hi_lo = to_grid(hi, lo.shape)
    r = corr(lo, hi_lo)
    report("phantom correlation", r >= args.min_corr,
           f"r = {r:.3f} between SmallPET and MiniPET (averaged to 2 mm); images max "
           f"{imgs['SmallPET'].max():.2f} / {imgs['MiniPET'].max():.2f} (each normalised to its own FOV)")
    for col, (title, data, scan) in enumerate([("SmallPET", lo, scans["SmallPET"]),
                                               ("MiniPET", hi, scans["MiniPET"]),
                                               ("MiniPET averaged to 2 mm", hi_lo, scans["SmallPET"])]):
        axes[0, col].imshow(data, cmap="bone", extent=extent(scan))
        axes[0, col].set_title(f"Random phantom #{args.index}: {title}", loc="left", fontsize=11)
        axes[0, col].set_xlabel("mm"); axes[0, col].set_ylabel("mm")

    # ------------------------------------------------------------------ 3. same Shepp-Logan
    print("\n3. Same Shepp-Logan on both scanners")
    sls = {}
    for name, scan in scans.items():
        sl_sino, _, _ = get_shepp_logan_sino(scan, device, box_mm=PHANTOM_BOX_MM, sigma_mm=BLUR_SIGMA_MM)
        sls[name] = sl_sino
    lo, hi = central(sls["SmallPET"]), central(sls["MiniPET"])
    hi_lo = to_grid(hi, lo.shape)
    r = corr(lo, hi_lo)
    report("Shepp-Logan correlation", r >= args.min_corr, f"r = {r:.3f}")
    for col, (title, data, scan) in enumerate([("SmallPET", lo, scans["SmallPET"]),
                                               ("MiniPET", hi, scans["MiniPET"]),
                                               ("MiniPET averaged to 2 mm", hi_lo, scans["SmallPET"])]):
        axes[1, col].imshow(data, cmap="bone", extent=extent(scan), vmin=0)
        axes[1, col].set_title(f"Shepp-Logan: {title}", loc="left", fontsize=11)
        axes[1, col].set_xlabel("mm"); axes[1, col].set_ylabel("mm")

    # ------------------------------------------------------------------ 4./5. pooled dataset
    print("\n4. Pooled dataset matches RandomEllipsoids (SmallPET)")
    scan = scans["SmallPET"]
    with tempfile.TemporaryDirectory() as tmp:               # tiny scratch pool, not your real one
        pool = load_or_make_pool(os.path.join(tmp, "pool.pt"), args.index + 2, tuple(scan.proj.in_shape),
                                 seed=args.seed, workers=1, voxel_size=scan.VOXEL_SIZE, box_mm=PHANTOM_BOX_MM)
    pooled_fixed = PooledEllipsoids(pool, scan.proj, device, args.index + 1, noise_interval=NOISE_INTERVAL,
                                    blur_sigma_mm=BLUR_SIGMA_MM, seed=args.seed, fixed=True)
    _, p_sino, p_img = pooled_fixed[args.index]
    d_img = float((p_img - imgs["SmallPET"]).abs().max())
    d_sino = float((p_sino - sinos["SmallPET"]).abs().max() / sinos["SmallPET"].abs().max())
    report("pooled image == RandomEllipsoids", d_img < 1e-4, f"max |diff| = {d_img:.2e}")
    report("pooled clean sinogram == RandomEllipsoids", d_sino < 1e-4, f"max rel. diff = {d_sino:.2e}")

    print("\n5. Pooled dataset determinism")
    pooled = PooledEllipsoids(pool, scan.proj, device, 4, noise_interval=NOISE_INTERVAL,
                              blur_sigma_mm=BLUR_SIGMA_MM, seed=args.seed)
    pooled.set_epoch(3); a = pooled[1][0]
    pooled.set_epoch(3); b = pooled[1][0]
    pooled.set_epoch(4); c = pooled[1][0]
    report("same epoch + index -> identical", torch.equal(a, b), "re-drawn sample matches")
    report("new epoch -> different sample", not torch.equal(a, c), "epoch 4 differs from epoch 3")

    # ------------------------------------------------------------------ 6. counts (info only)
    print("\n6. Counts per LOR at noise level 1 (info: same noise level != same counts across scanners)")
    for name, s in sinos.items():
        nz = s[s > 0]
        print(f"  {name:9s} total {float(s.sum()):12.4g}   mean per non-zero LOR {float(nz.mean()):8.3g}   "
              f"bins {s.numel():,} ({nz.numel() / s.numel():.0%} non-zero)")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\nSaved {args.out}.  {len(RESULTS) - n_fail}/{len(RESULTS)} checks passed"
          + ("" if not n_fail else " - look at the FAIL lines before training."))