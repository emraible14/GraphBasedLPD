"""
Mouse sinogram (sino40min.sino.mnc) reconstructed by every trained LPD model, the same way
Simone does it in chapter_results_1.ipynb:

    sinogram  nibabel -> torchvision resize to (111 radial, 210 views) -> (R, V, P)   [load_miniPET_sino]
    image     slice SLICE_TO_PLOT = 17 of the (W, D, H) volume, grey scale (0, 1.5)
    GT        none by default (data/GT.mnc is not the matching image); --img PATH adds one

--train_scan selects which trained models are used:
    MiniPET      models trained on the full 35-ring MiniPET: the whole sinogram is reconstructed
                 and slice --slice is shown directly (exactly Simone's setting)
    MiniPETSlab  models trained on a --slab_rings slab: the 35-plane sinogram is cut to the slab
                 of planes centred on the plotted slice and only that slab is reconstructed. With
                 max ring difference 0 every plane is one ring, so plane p of the file is ring p,
                 and slice 17 of the full volume is slice 17 - start of the slab.

MLEM: a fixed --mlem_iters iterations (default 20); 0 = no MLEM panel.

Layout (--cols 3): top row = reference slot (empty unless --img), MLEM, then the models labelled
and ordered as in the other reconstruction figures (UNet3D | SG-GLM local+shift, SG-GLM learned,
SG-UNet local+shift on the second row). One figure per training seed.

Usage (from the project root):
    python mouse_slice.py --train_scan MiniPET
    python mouse_slice.py --train_scan MiniPET --seed 100
    python mouse_slice.py --train_scan MiniPETSlab --slab_rings 12
    python mouse_slice.py --train_scan MiniPET --weights best
    python mouse_slice.py --train_scan MiniPET --fill_gaps        # gaps masked + filled (no gap streaks)
    python mouse_slice.py --train_scan MiniPET --mlem_iters 30    # another MLEM count
"""
import argparse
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

from analysis_lpd import (all_seeds, find_runs, group_models, load_states, seed_columns, seed_tag,
                          set_labels)
from lpd_training import build_model
from utils.scanners import MiniPETScanner, MiniPETSlabScanner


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


@torch.no_grad()
def mlem(proj, y, n_iter, mask=None, eps=1e-8):
    """MLEM on the sinogram; x_0 = 1. mask (bool, like y): use only the measured bins
    (None = all bins, as in Simone's pipeline)."""
    y = torch.clamp_min(y, 0).float()
    m = torch.ones_like(y) if mask is None else mask.float()
    sens = proj.adjoint(m)
    x = torch.ones(tuple(proj.in_shape), device=y.device, dtype=y.dtype)
    for _ in range(n_iter):
        x = x * proj.adjoint(m * y / (proj(x) + eps)) / (sens + eps)
    return x


def load_gap_mask(device, file_path, shape_rv, zero_tol=1e-3, min_plane_fraction=0.5):
    """True = measured bin, False = detector-module gap / outside the FOV, resized like the
    sinogram. The gaps are stored as (near) zero and have the same pattern in every plane."""
    data = np.asarray(nib.load(file_path).get_fdata())                     # (planes, radial, views)
    gap2d = (np.abs(data) <= zero_tol).mean(axis=0) >= min_plane_fraction   # (radial, views)
    valid = torch.as_tensor(np.broadcast_to(~gap2d, data.shape).copy(), dtype=torch.float32, device=device)
    valid = rearrange(TF.resize(valid, list(shape_rv)), "a b c -> b c a")   # same resize as the sinogram
    return valid > 0.999                                                    # partly-gap bins count as gaps


def graph_norm_of(name):
    """GroupNorm groups of a run, from its folder name (..._gn8...); 0 = none."""
    m = re.search(r"_gn(\d+)", name)
    return int(m.group(1)) if m else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sino", default="sino40min.sino.mnc")
    p.add_argument("--img", default=None, help="reference image to show first (default: none)")
    p.add_argument("--train_scan", default="MiniPETSlab", choices=["MiniPET", "MiniPETSlab"],
                   help="scanner the models were trained on")
    p.add_argument("--slab_rings", type=int, default=12, help="rings of the MiniPETSlab (MiniPETSlab only)")
    p.add_argument("--slice", type=int, default=17, help="slice of the full 35-ring volume to show (Simone: 17)")
    p.add_argument("--weights", default="final", choices=["final", "best"])
    p.add_argument("--seeds", "--seed", dest="seeds", type=int, nargs="+", default=None,
                   help="training seed(s); one figure per seed (default: all seeds found)")
    p.add_argument("--only", nargs="*", default=None, help="models: folder names or names without _s<seed>")
    p.add_argument("--mlem_iters", type=int, default=20, help="MLEM iterations; 0 = no MLEM panel")
    p.add_argument("--clim", type=float, default=1.5, help="grey-scale max (Simone: 1.5 for the mouse)")
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--fill_gaps", action="store_true",
                   help="mask the detector-module gaps in MLEM and fill them with A x_MLEM for the "
                        "networks (default: Simone's pipeline, gaps passed in as zeros)")
    args = p.parse_args()

    logger.remove(); logger.add(sys.stderr, level="WARNING")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- scanner and the matching part of the sinogram
    sino_full = load_miniPET_sino(device, args.sino)                       # (111, 210, 35)
    n_planes = sino_full.shape[2]

    if args.train_scan == "MiniPET":
        scan = MiniPETScanner(device)
        start, k = 0, n_planes                                              # whole sinogram
        label = "full"
    else:
        scan = MiniPETSlabScanner(device, num_rings=args.slab_rings)
        k = args.slab_rings
        start = min(max(args.slice - k // 2, 0), n_planes - k)              # slab of k planes around the slice
        label = f"slab{k}"

    sino = sino_full[:, :, start:start + k].contiguous()                    # (111, 210, k)
    mask = None
    if args.fill_gaps:
        mask = load_gap_mask(device, args.sino, sino_full.shape[:2])[:, :, start:start + k].contiguous()
        print(f"Gap mask: {100 * (1 - float(mask.float().mean())):.1f}% of bins are gaps / outside the FOV")
    s = args.slice - start                                                  # plotted slice in the reconstructed volume
    if tuple(sino.shape) != tuple(scan.proj.out_shape):
        sys.exit(f"sinogram {tuple(sino.shape)} != scanner sinogram {tuple(scan.proj.out_shape)}")
    print(f"Sinogram {tuple(sino_full.shape)} -> planes {start}..{start + k - 1}; "
          f"slice {args.slice} = reconstructed slice {s}")

    root = f"outputs/LPD/{scan.tag()}"
    out_dir = os.path.join(root, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    head = []                                                               # (title, 2D image): reference, MLEM
    ref = None                                         # first panel; left empty until the right GT exists
    if args.img:
        if os.path.exists(args.img):
            ref = ("Reference", load_miniPET_img(device, args.img)[:, args.slice, :].cpu().numpy())
        else:
            print(f"No reference image at {args.img}: left empty")
    head.append(ref)

    # ---------------- MLEM, fixed number of iterations (also the gap filler with --fill_gaps)
    net_in = sino
    if args.mlem_iters > 0 or args.fill_gaps:
        rec = mlem(scan.proj, sino, max(args.mlem_iters, 30) if args.fill_gaps else args.mlem_iters, mask)
        if args.mlem_iters > 0:
            shown = rec if not args.fill_gaps or args.mlem_iters >= 30 else mlem(scan.proj, sino, args.mlem_iters, mask)
            head.append((f"MLEM ({args.mlem_iters} it.{', gaps masked' if mask is not None else ''})",
                         shown[:, s, :].cpu().numpy()))
        if mask is not None:                                                # complete, consistent input
            net_in = torch.where(mask, sino.clamp_min(0), scan.proj(rec))

    # ---------------- every trained model
    runs = find_runs(root, args.only, None if args.seeds is None else set(args.seeds))
    if not runs:
        sys.exit(f"No experiment folders found in {root}" + (f" for seeds {args.seeds}" if args.seeds else ""))
    models = group_models(runs)
    set_labels(models)                                                      # readable names, as in the other figures
    seeds = all_seeds(models)
    states = load_states(runs, args.weights)
    norm_value = float(scan.proj.norm(xp, str(device))) ** 2
    volumes, slices = {}, {}
    for name, exp, _ in runs:
        if name not in states:
            continue
        model = build_model(exp, scan, norm_value, device)
        model.load_state_dict(states[name]["state"], strict=True)
        model.eval()
        with torch.no_grad():
            out = model(net_in[None, None].float())[0]                       # (W, k, H)
        volumes[name] = out.cpu().numpy()
        slices[name] = volumes[name][:, s, :]
        print(f"  {name}: done")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    np.savez(os.path.join(out_dir, f"mouse_{label}{'_filled' if args.fill_gaps else ''}_volumes.npz"), **volumes)

    # ---------------- figures, as Simone's plot_images: one slice per panel, clim (0, clim); one per seed
    for seed in seeds:
        cols_seed = seed_columns(models, seed, slices)                      # [(folder, label, exp)], plot order
        if not cols_seed:
            continue
        # top row: reference slot (empty without --img), MLEM, first model; then the rest in plot order
        panels = head + [(lab, slices[folder]) for folder, lab, _ in cols_seed]
        cols = min(args.cols, len(panels))
        rows = int(np.ceil(len(panels) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.5 * rows), squeeze=False)
        for ax, panel in zip(axes.ravel(), panels):
            if panel is None:                                               # empty reference slot
                continue
            title, img = panel
            ax.imshow(img, cmap="bone", vmin=0, vmax=args.clim)
            ax.set_title(title, fontsize=10)
        for ax in axes.ravel():
            ax.axis("off")
        fig.tight_layout()
        path = os.path.join(out_dir, f"mouse_slice{args.slice}_{label}{'_filled' if args.fill_gaps else ''}"
                                     f"_{args.weights}_{seed_tag(seed)}.png")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")