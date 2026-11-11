"""
Compare the intensity scale of the training data with the real mouse sinogram.

Prints, for a few training phantoms (same generator and settings as lpd_training.py):
    image max, mean of the non-zero voxels, fraction of non-zero voxels, number of grey levels
    clean / noisy sinogram max and mean
and the same sinogram statistics for the mouse data (loaded exactly as in mouse_slice.py).

Simone's training images are always normalised to [0, 1] (max exactly 1). If your image max is
also ~1 and the mouse sinogram is in the same range as your training sinograms, the intensity
scale is not the problem.

Usage (from the project root, next to lpd_training.py):
    python check_intensity.py
    python check_intensity.py --scan MiniPETSlab --slab_rings 12 --n 10
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import nibabel as nib
import torch
import torchvision.transforms.functional as TF
from einops import rearrange

sys.path.append(os.getcwd())

from lpd_training import BLUR_SIGMA_MM, NOISE_INTERVAL, PHANTOM_BOX_MM
from utils.dataset import RandomEllipsoids
from utils.scanners import MiniPETScanner, MiniPETSlabScanner


def sino_stats(s):
    s = s.float()
    nz = s[s > 0]
    return f"max {float(s.max()):8.2f} | mean {float(s.mean()):7.3f} | mean of non-zero {float(nz.mean()):7.3f}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scan", default="MiniPET", choices=["MiniPET", "MiniPETSlab"])
    p.add_argument("--slab_rings", type=int, default=12)
    p.add_argument("--n", type=int, default=5, help="training phantoms to check")
    p.add_argument("--sino", default="sino40min.sino.mnc", help="mouse sinogram (skipped if missing)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scan = (MiniPETScanner(device) if args.scan == "MiniPET"
            else MiniPETSlabScanner(device, num_rings=args.slab_rings))

    print(f"\nTraining phantoms on {args.scan} (box {PHANTOM_BOX_MM} mm, blur {BLUR_SIGMA_MM} mm, "
          f"noise {NOISE_INTERVAL})")
    ds = RandomEllipsoids(device, projector=scan.proj, n_imgs=args.n, noise_interval=NOISE_INTERVAL,
                          phantom_box_mm=PHANTOM_BOX_MM, blur_sigma_mm=BLUR_SIGMA_MM, seed=0, fixed=True)
    for i in range(args.n):
        sino_noisy, sino_clean, img = ds[i]
        img = img.float()
        nz = img[img > 0.01]
        levels = len(torch.unique(torch.round(img * 100)))          # distinct grey levels (1 % steps)
        print(f"  phantom {i}: image max {float(img.max()):.3f} | mean of non-zero {float(nz.mean()):.3f} | "
              f"{float((img > 0.01).float().mean()):.1%} non-zero | ~{levels} grey levels")
        print(f"             clean sino {sino_stats(sino_clean)}")
        print(f"             noisy sino {sino_stats(sino_noisy)}")

    if os.path.exists(args.sino):
        sino = torch.Tensor(nib.load(args.sino).get_fdata()).to(device)          # as load_miniPET_sino
        sino = rearrange(TF.resize(sino, [111, 210]), "a b c -> b c a")          # (R, V, 35)
        print(f"\nMouse sinogram ({args.sino}, all 35 planes, Simone's resize)")
        print(f"             mouse sino {sino_stats(sino)}")
        print(f"             negative values: {float((sino < 0).float().mean()):.2%} of bins")
    else:
        print(f"\nNo mouse sinogram at {args.sino}: skipped")