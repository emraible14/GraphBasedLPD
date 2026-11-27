"""
Turn an XCAT activity phantom into a test image on the grid of one of the scanners.

XCAT is a human phantom (here ~4 mm voxels, a whole body over 449 slices); the scanners have an
80 mm field of view. An axial slab around --z_center is therefore SCALED DOWN, by the same factor
in all three directions so the anatomy is not distorted, until the body cross-section fills
--fill of the field of view. The result is "realistic anatomy at small-animal scale".

Input:  .npy of shape (frames, Z, Y, X) or (Z, Y, X); axis Z along the body (index 0 = feet).
Output: data/xcat_<scanner>_f<frame>_z<z_center>.pt  {"image": (W, D, H) float32, max 1, ...}
        and a preview PNG next to it. Use it with
            python analysis_lpd.py --train_scan ... --scans <scanner> --xcat <that .pt file>

Usage (from the project root)
    python prepare_xcat.py respiratory_only.npy --overview          # coronal view with slice numbers
    python prepare_xcat.py respiratory_only.npy --scan MiniPET --z_center 330
    python prepare_xcat.py respiratory_only.npy --scan MicroPET --z_center 330 --crop_lr 18 110
    python prepare_xcat.py respiratory_only.npy --grid 147 35 147 --voxel 0.544 1.143 0.544 --z_center 330
                                                       # explicit grid, without building the scanner
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.getcwd())


def resize_axis(a, n, axis):
    """Linear interpolation of one axis to n samples (pixel centres, like align_corners=False)."""
    m = a.shape[axis]
    x = (np.arange(n) + 0.5) * m / n - 0.5
    x = np.clip(x, 0, m - 1)
    i0 = np.floor(x).astype(int)
    i1 = np.minimum(i0 + 1, m - 1)
    w = (x - i0).astype(a.dtype)
    shape = [1] * a.ndim
    shape[axis] = n
    w = w.reshape(shape)
    return np.take(a, i0, axis=axis) * (1 - w) + np.take(a, i1, axis=axis) * w


def resize(a, size):
    """Trilinear resize of a 3D array to size (separable)."""
    for axis, n in enumerate(size):
        a = resize_axis(a, n, axis)
    return a


def load_frame(path, frame):
    a = np.load(path, mmap_mode="r")
    if a.ndim == 4:
        a = a[frame]
    if a.ndim != 3:
        raise ValueError(f"expected (frames, Z, Y, X) or (Z, Y, X), got {a.shape}")
    return np.asarray(a, dtype=np.float32)                  # one frame (~30 MB) in memory


def overview(a, path):
    """Coronal and sagittal maximum projections with slice numbers, to choose --z_center."""
    Z = a.shape[0]
    fig, axes = plt.subplots(1, 3, figsize=(10, 9), gridspec_kw=dict(width_ratios=[1, 0.6, 0.5]))
    for ax, img, title in ((axes[0], a.max(axis=1), "coronal MIP"), (axes[1], a.max(axis=2), "sagittal MIP")):
        ax.imshow(img, cmap="bone", aspect="auto", origin="lower", extent=(0, img.shape[1], 0, Z))
        ax.set_title(title); ax.set_xticks([])
        ax.set_yticks(range(0, Z, 25)); ax.grid(axis="y", color="#eb6834", lw=0.4, alpha=0.6)
    axes[0].set_ylabel("slice index (axis 0)")
    axes[2].plot(a.sum(axis=(1, 2)), np.arange(Z), color="#2a78d6")
    axes[2].set_ylim(0, Z); axes[2].set_title("activity per slice"); axes[2].set_yticks(range(0, Z, 25))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"saved {path}: choose --z_center from the slice numbers")


def bbox(mask):
    """(start, stop) per axis of the True region."""
    out = []
    for d in range(mask.ndim):
        idx = np.nonzero(mask.any(axis=tuple(i for i in range(mask.ndim) if i != d)))[0]
        out.append((int(idx[0]), int(idx[-1]) + 1) if idx.size else (0, mask.shape[d]))
    return out


def crop_padded(a, z, y, x):
    """a[z0:z1, y0:y1, x0:x1] with zero padding where the ranges leave the array."""
    out = np.zeros((z[1] - z[0], y[1] - y[0], x[1] - x[0]), dtype=a.dtype)
    src = [(max(r[0], 0), min(r[1], n)) for r, n in zip((z, y, x), a.shape)]
    dst = [(s[0] - r[0], s[1] - r[0]) for s, r in zip(src, (z, y, x))]
    if all(s[1] > s[0] for s in src):
        out[dst[0][0]:dst[0][1], dst[1][0]:dst[1][1], dst[2][0]:dst[2][1]] = \
            a[src[0][0]:src[0][1], src[1][0]:src[1][1], src[2][0]:src[2][1]]
    return out


def prepare(a, z_center, grid, voxel, fill=0.85, aspect=1.0, crop_ap=None, crop_lr=None, thresh=0.01):
    """Scale a slab of a (Z, Y, X) around z_center onto the grid (W, D, H) with voxel sizes (mm).
    aspect = source slice thickness / source pixel width (1 for cubic voxels).
    Returns (image (W, D, H), info)."""
    W, D, H = grid
    vw, vd, vh = voxel
    Z = a.shape[0]
    fov = min(W * vw, H * vh)                               # transaxial field of view (mm)

    def extent(z0, z1):
        """Square transaxial crop (y range, x range, side) around the body in slices z0..z1."""
        sl = a[max(z0, 0):min(z1, Z)]
        (y0, y1), (x0, x1) = bbox(sl.max(axis=0) > thresh * max(float(a.max()), 1e-12))
        if crop_ap: y0, y1 = crop_ap
        if crop_lr: x0, x1 = crop_lr
        side = max(y1 - y0, x1 - x0)
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        ys, xs = int(round(cy - side / 2)), int(round(cx - side / 2))
        return (ys, ys + side), (xs, xs + side), side

    # body size from a first guess of the slab, then the slab that matches the scanner's axial length
    _, _, side = extent(z_center - 20, z_center + 20)
    for _ in range(2):
        m = fill * fov / side                               # mm (in the scanner) per source pixel
        nz = max(1, int(round(D * vd / (m * aspect))))      # source slices that fill the axial FOV
        z0 = z_center - nz // 2
        yr, xr, side = extent(z0, z0 + nz)
    m = fill * fov / side
    nz = max(1, int(round(D * vd / (m * aspect))))
    z0 = z_center - nz // 2

    block = crop_padded(a, (z0, z0 + nz), yr, xr)            # (nz, side, side)
    n_in = int(round(side * m / vw))                         # transaxial size in target pixels (= fill * W)
    t = resize(block, (D, n_in, n_in))                       # (D, Y', X')

    img = np.zeros((W, D, H), dtype=np.float32)
    w0, h0 = (W - n_in) // 2, (H - n_in) // 2
    img[w0:w0 + n_in, :, h0:h0 + n_in] = t.transpose(2, 0, 1)   # X -> W, Z -> D, Y -> H
    img = np.clip(img, 0, None)
    img /= max(float(img.max()), 1e-12)                      # max 1, like the training images
    info = dict(z_range=(z0, z0 + nz), y_range=yr, x_range=xr, scale_mm_per_src_pixel=m,
                downscale_vs_4mm=4.0 / m, fill=fill, aspect=aspect, grid=tuple(grid), voxel=tuple(voxel))
    return img, info


def preview(a, img, info, path):
    W, D, H = img.shape
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[0.8, 1, 1, 1]))
    cor = a.max(axis=1)
    axes[0].imshow(cor, cmap="bone", aspect="auto", origin="lower")
    z0, z1 = info["z_range"]; x0, x1 = info["x_range"]
    axes[0].add_patch(plt.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="#eb6834", lw=1.5))
    axes[0].set_title("slab in the phantom (coronal MIP)"); axes[0].set_xticks([])
    vw, vd, vh = info["voxel"]                               # mm: show every slice in true proportions
    axes[1].imshow(img[:, D // 2, :], cmap="bone", vmin=0, vmax=1, aspect=vw / vh)
    axes[1].set_title("central axial slice")
    axes[2].imshow(img[W // 2, :, :], cmap="bone", vmin=0, vmax=1, aspect=vd / vh)    # rows = axial
    axes[2].set_title("central slice (W), axial vertical")
    axes[3].imshow(img[:, :, H // 2], cmap="bone", vmin=0, vmax=1, aspect=vw / vd)    # columns = axial
    axes[3].set_title("central slice (H), axial horizontal")
    for ax in axes[1:]:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"grid {tuple(img.shape)}, {info['scale_mm_per_src_pixel']:.3f} mm per source pixel "
                 f"(~{info['downscale_vs_4mm']:.1f}x smaller than a 4 mm XCAT voxel), fill {info['fill']:.0%}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"saved {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path")
    p.add_argument("--frame", type=int, default=0, help="respiratory frame (4D input)")
    p.add_argument("--overview", action="store_true", help="only save the coronal overview with slice numbers")
    p.add_argument("--z_center", type=int, default=None, help="central slice of the slab (axis 0)")
    p.add_argument("--scan", default="MiniPET", help="scanner whose image grid is used (utils.scanners.get_scan)")
    p.add_argument("--slab_rings", type=int, default=12)
    p.add_argument("--grid", type=int, nargs=3, default=None, metavar=("W", "D", "H"),
                   help="explicit image grid instead of --scan")
    p.add_argument("--voxel", type=float, nargs=3, default=None, metavar=("VW", "VD", "VH"),
                   help="explicit voxel size (mm) with --grid")
    p.add_argument("--fill", type=float, default=0.85, help="fraction of the transaxial FOV the body fills")
    p.add_argument("--aspect", type=float, default=1.0,
                   help="source slice thickness / pixel width (XCAT slice_width / pixel_width; 1 = cubic)")
    p.add_argument("--crop_ap", type=int, nargs=2, default=None, help="axis-1 range to keep (default: body)")
    p.add_argument("--crop_lr", type=int, nargs=2, default=None, help="axis-2 range to keep, e.g. to drop the arms")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    a = load_frame(args.path, args.frame)
    name = os.path.splitext(os.path.basename(args.path))[0]
    os.makedirs("data", exist_ok=True)
    if args.overview or args.z_center is None:
        overview(a, os.path.join("data", f"{name}_f{args.frame}_overview.png"))
        sys.exit(0)

    import torch                                             # only for get_scan and saving the .pt
    if args.grid:
        if not args.voxel:
            sys.exit("--grid needs --voxel")
        grid, voxel, tag = tuple(args.grid), tuple(args.voxel), "grid" + "x".join(map(str, args.grid))
    else:
        from utils.scanners import get_scan
        scan = get_scan(args.scan, torch.device("cpu"), args.slab_rings)
        grid = tuple(int(n) for n in scan.proj.in_shape)
        voxel = tuple(float(v) for v in scan.VOXEL_SIZE)
        tag = scan.tag()

    img, info = prepare(a, args.z_center, grid, voxel, args.fill, args.aspect, args.crop_ap, args.crop_lr)
    out = args.out or os.path.join("data", f"xcat_{tag}_f{args.frame}_z{args.z_center}.pt")
    torch.save({"image": torch.from_numpy(img), "source": os.path.abspath(args.path), "frame": args.frame,
                "z_center": args.z_center, **info}, out)
    print(f"saved {out}: image {tuple(img.shape)}, slab z {info['z_range']}, "
          f"{info['scale_mm_per_src_pixel']:.3f} mm per source pixel")
    preview(a, img, info, os.path.splitext(out)[0] + ".png")