"""
Show the 16 orientations the pooled dataset can produce for one phantom.

The transforms are exactly those in PooledEllipsoids.__getitem__, in the same order:
    rotate k * 90 deg in the W-H plane (around the scanner axis D), k = 0..3
    then optionally mirror along W
    then optionally mirror along D (axial flip)
To make every orientation easy to tell apart, an asymmetric orange "tripod" marker (three rods
of different lengths along W, D and H, meeting in one corner) is added to the volume for the
picture only. It is transformed together with the phantom, so you can follow where its corner
goes and see the handedness change on a mirror.

Outputs
    augment_3d.png    4 x 4 grid of 3D views (rows: rotation, columns: W / D flips),
                      scanner axis D drawn vertically
    augment_mip.png   the same 16 variants as maximum-intensity projections:
                      in-plane (W-H, along D) and side view (W-D, along H)

Usage (from the project root)
    python show_augmentations.py                         # SmallPET, phantom 0 of the training pool
    python show_augmentations.py --index 5 --scan SmallPET
    python show_augmentations.py --no_marker --blur      # phantom only, blurred as in training
"""
import argparse
import glob
import os
import sys
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(os.getcwd())

from lpd_training import BLUR_SIGMA_MM, NOISE_INTERVAL, PHANTOM_BOX_MM
from utils.dataset import RandomEllipsoids
from utils.scanners import SmallPETScanner, MiniPETScanner, MiniPETSlabScanner
from utils.training_utils import blur_mm

PHANTOM_COLOUR, MARKER_COLOUR = "#2a78d6", "#eb6834"


def load_phantom(scan, args):
    """Unblurred phantom `index`: from the training pool file if it exists, else drawn directly
    with the same random numbers the pool uses (RandomEllipsoids, fixed seeding)."""
    pattern = f"data/pool_{scan.tag()}_box{PHANTOM_BOX_MM:g}mm_train_s{args.data_seed}.pt"
    files = glob.glob(pattern)
    if files:
        cached = torch.load(files[0], weights_only=False)
        pool = cached["pool"] if isinstance(cached, dict) else cached
        print(f"Phantom {args.index} from {files[0]}")
        return pool[args.index].float()
    print(f"No pool at {pattern}: drawing phantom {args.index} directly (same random numbers)")
    ds = RandomEllipsoids(torch.device("cpu"), projector=scan.proj, n_imgs=args.index + 1,
                          noise_interval=NOISE_INTERVAL, phantom_box_mm=PHANTOM_BOX_MM,
                          blur_sigma_mm=BLUR_SIGMA_MM, seed=args.data_seed, fixed=True)
    ds.rng = np.random.default_rng((args.data_seed, args.index))
    return ds.generate_3d_ellipsoids().float().cpu()


def tripod(shape):
    """Asymmetric marker: rods of length ~40 % W, ~60 % D, ~20 % H from one corner (+W, +D, +H)."""
    W, D, H = shape
    m = torch.zeros(shape)
    cw, cd, ch = int(0.85 * W), int(0.85 * D), int(0.85 * H)
    t = max(1, W // 40)                                         # rod thickness (voxels)
    m[cw - int(0.4 * W):cw + 1, cd - t:cd + 1, ch - t:ch + 1] = 1          # long rod along W
    m[cw - t:cw + 1, cd - int(0.6 * D):cd + 1, ch - t:ch + 1] = 1          # medium rod along D
    m[cw - t:cw + 1, cd - t:cd + 1, ch - int(0.2 * H):ch + 1] = 1          # short rod along H
    return m


def augment(img, k, flip_w, flip_d):
    """Exactly the PooledEllipsoids order: rot90 in the W-H plane, then W mirror, then D mirror."""
    out = torch.rot90(img, k, dims=(0, 2))
    if flip_w:
        out = out.flip(0)
    if flip_d:
        out = out.flip(1)
    return out


VARIANTS = [(k, fw, fd) for k in range(4) for fw in (False, True) for fd in (False, True)]


def label(k, fw, fd):
    parts = [f"rot {90 * k}°"]
    parts += ["W mirror"] if fw else []
    parts += ["D flip"] if fd else []
    return " + ".join(parts) if (fw or fd or k) else "original"


def points(vol, vox, thresh, max_pts, rng):
    """Voxel centres (mm) above thresh * max, subsampled for plotting."""
    idx = np.argwhere(vol > thresh * max(vol.max(), 1e-8))
    if len(idx) > max_pts:
        idx = idx[rng.choice(len(idx), max_pts, replace=False)]
    xyz = (idx + 0.5) * np.asarray(vox)
    return xyz, vol[tuple(idx.T)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan", default="SmallPET")
    parser.add_argument("--slab_rings", type=int, default=8)
    parser.add_argument("--index", type=int, default=0, help="pool phantom to show")
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--blur", action="store_true", help="blur as in training (default: unblurred, sharper)")
    parser.add_argument("--no_marker", action="store_true", help="hide the orange orientation marker")
    parser.add_argument("--threshold", type=float, default=0.25, help="show voxels above this fraction of max")
    parser.add_argument("--max_points", type=int, default=5000, help="points per 3D view")
    parser.add_argument("--elev", type=float, default=22)
    parser.add_argument("--azim", type=float, default=-55)
    args = parser.parse_args()

    if args.scan == 'SmallPET':
        scan = SmallPETScanner(torch.device("cpu"))
    elif args.scan == 'MiniPET':
        scan = MiniPETScanner(torch.device("cpu"))
    elif args.scan == 'MiniPETSlab':
        scan = MiniPETSlabScanner(torch.device("cpu"), num_rings=args.slab_rings)
    else:
        print(f"Incorrect scanner {args.scan} passed. Defaulting to 'SmallPET'")   
        scan = SmallPETScanner(torch.device("cpu"))

    vox = [float(v) for v in scan.VOXEL_SIZE]                      # (W, D, H) mm
    phantom = load_phantom(scan, args)
    if args.blur:
        phantom = blur_mm(phantom, vox, BLUR_SIGMA_MM)
    marker = None if args.no_marker else tripod(tuple(phantom.shape))
    W, D, H = phantom.shape
    extent_mm = (W * vox[0], H * vox[2], D * vox[1])                # plotted as x = W, y = H, z = D
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ 3D views
    fig = plt.figure(figsize=(16, 16))
    for n, (k, fw, fd) in enumerate(VARIANTS):
        ax = fig.add_subplot(4, 4, n + 1, projection="3d")
        vol = augment(phantom, k, fw, fd).numpy()
        xyz, val = points(vol, vox, args.threshold, args.max_points, rng)
        ax.scatter(xyz[:, 0], xyz[:, 2], xyz[:, 1], s=2, c=PHANTOM_COLOUR,
                   alpha=np.clip(0.15 + 0.6 * val / max(val.max(), 1e-8), 0, 1), depthshade=False)
        if marker is not None:
            mxyz, _ = points(augment(marker, k, fw, fd).numpy(), vox, 0.5, 2000, rng)
            ax.scatter(mxyz[:, 0], mxyz[:, 2], mxyz[:, 1], s=6, c=MARKER_COLOUR, depthshade=False)
        cx, cy = extent_mm[0] / 2, extent_mm[1] / 2                  # scanner axis through the centre
        ax.plot([cx, cx], [cy, cy], [0, extent_mm[2]], color="#52514e", linewidth=1, linestyle="--")
        ax.set_xlim(0, extent_mm[0]); ax.set_ylim(0, extent_mm[1]); ax.set_zlim(0, extent_mm[2])
        ax.set_box_aspect(extent_mm)
        ax.set_xlabel("W [mm]", fontsize=7, labelpad=-8); ax.set_ylabel("H [mm]", fontsize=7, labelpad=-8)
        ax.set_zlabel("D (axis) [mm]", fontsize=7, labelpad=-8)
        ax.tick_params(labelsize=5, pad=-3)
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.set_title(label(k, fw, fd), fontsize=10)
    fig.suptitle(f"{args.scan} phantom {args.index}: the 16 training orientations "
                 f"(rows: in-plane rotation, columns: W mirror / D flip; dashed = scanner axis)",
                 fontsize=12, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig("augment_3d.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------------ maximum-intensity projections
    fig, axes = plt.subplots(4, 8, figsize=(18, 10.5))
    for n, (k, fw, fd) in enumerate(VARIANTS):
        vol = augment(phantom, k, fw, fd)
        if marker is not None:
            vol = torch.maximum(vol, augment(marker, k, fw, fd) * phantom.max())
        r, c = divmod(n, 4)
        top = axes[r, 2 * c]
        top.imshow(vol.amax(dim=1).numpy(), cmap="bone",                       # along D: W x H
                   extent=(0, H * vox[2], W * vox[0], 0))
        top.set_title(label(k, fw, fd), fontsize=8)
        side = axes[r, 2 * c + 1]
        side.imshow(vol.amax(dim=2).numpy().T, cmap="bone", aspect="auto",      # along H: D x W
                    extent=(0, W * vox[0], D * vox[1], 0))
        side.set_title("side view W–D (D stretched)", fontsize=8)
        for a in (top, side):
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{args.scan} phantom {args.index}: maximum-intensity projections — in-plane (W–H) "
                 f"and side view (W–D) for each orientation", fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig("augment_mip.png", dpi=130)
    plt.close(fig)
    print("Saved augment_3d.png and augment_mip.png")