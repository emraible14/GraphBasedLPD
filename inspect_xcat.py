"""
Inspect a large XCAT / MOBY .npy volume without loading it into memory, and write a small
summary that can be shared:

    python inspect_xcat.py path/to/phantom.npy
    python inspect_xcat.py path/to/phantom.npy --small 4      # also save every 4th voxel (float16)

Prints shape, dtype, value statistics, whether it looks like a label map or an activity map,
the bounding box of the object, and lists other files in the same folder (XCAT parameter /
log files contain the voxel size). Saves <name>_overview.png (central slices + maximum
intensity projections along every axis) and, with --small, <name>_small.npy.
"""
import argparse
import os
import sys

import numpy as np


def strided(a, max_voxels=2e7):
    """A view of every k-th voxel along each axis with at most ~max_voxels voxels."""
    k = max(1, int(np.ceil((a.size / max_voxels) ** (1 / a.ndim))))
    return a[tuple(slice(None, None, k) for _ in range(a.ndim))], k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--small", type=int, default=0, help="also save every N-th voxel as float16 (0 = no)")
    args = p.parse_args()

    a = np.load(args.path, mmap_mode="r")                     # not read into memory
    name = os.path.splitext(os.path.basename(args.path))[0]
    out_dir = os.path.dirname(os.path.abspath(args.path))
    print(f"file        {args.path}")
    print(f"shape       {a.shape}")
    print(f"dtype       {a.dtype}")
    print(f"size        {a.nbytes / 1e9:.2f} GB")

    if a.ndim == 4:                                            # e.g. time frames / channels
        print(f"4D array: summary uses index 0 of the axis with size {min(a.shape)}")
        ax = int(np.argmin(a.shape))
        a = np.take(a, 0, axis=ax)

    s, k = strided(a)
    s = np.asarray(s, dtype=np.float64)
    nz = s[s != 0]
    print(f"\nstatistics on every {k}-th voxel ({s.size:,} voxels):")
    print(f"  min {s.min():.6g} | max {s.max():.6g} | mean {s.mean():.6g}")
    print(f"  zero voxels {100 * (1 - nz.size / s.size):.1f}%")
    if nz.size:
        print(f"  non-zero: mean {nz.mean():.6g} | percentiles 1/50/99: "
              + " / ".join(f"{np.percentile(nz, q):.6g}" for q in (1, 50, 99)))
    vals = np.unique(s)
    if vals.size <= 60:
        print(f"  {vals.size} distinct values -> probably a LABEL map or piecewise-constant activity:")
        print("  " + ", ".join(f"{v:.6g}" for v in vals))
    else:
        print(f"  {vals.size}+ distinct values -> continuous map (activity or attenuation)")

    # bounding box of the object (in voxels of the full array)
    mask = s > (0.01 * s.max() if s.max() > 0 else 0)
    if mask.any():
        print("\nobject bounding box (voxel index range per axis, full resolution):")
        for d in range(s.ndim):
            other = tuple(i for i in range(s.ndim) if i != d)
            idx = np.nonzero(mask.any(axis=other))[0]
            print(f"  axis {d}: {idx[0] * k} .. {idx[-1] * k}  (of {a.shape[d]})")

    # overview figure: central slice and MIP along every axis
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
        for d in range(3):
            sl = np.take(s, s.shape[d] // 2, axis=d)
            mip = s.max(axis=d)
            axes[0, d].imshow(sl, cmap="bone"); axes[0, d].set_title(f"central slice, axis {d}")
            axes[1, d].imshow(mip, cmap="bone"); axes[1, d].set_title(f"max projection, axis {d}")
        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{name}: shape {a.shape}, shown every {k}-th voxel")
        fig.tight_layout()
        png = os.path.join(out_dir, f"{name}_overview.png")
        fig.savefig(png, dpi=110)
        print(f"\nsaved {png}")
    except Exception as e:
        print(f"\n(no overview figure: {e})")

    if args.small:
        small = np.asarray(a[tuple(slice(None, None, args.small) for _ in range(a.ndim))], dtype=np.float16)
        path = os.path.join(out_dir, f"{name}_small.npy")
        np.save(path, small)
        print(f"saved {path}: shape {small.shape}, {small.nbytes / 1e6:.1f} MB")

    others = sorted(f for f in os.listdir(out_dir) if not f.startswith(name))
    print("\nother files in the same folder (look for .par / .log / .txt with the voxel size):")
    for f in others[:30]:
        print(f"  {f}")


if __name__ == "__main__":
    sys.exit(main())