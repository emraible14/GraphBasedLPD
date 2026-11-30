"""
Intermediate LPD steps on the Shepp-Logan phantom: for every model, the dual output h_i
(sinogram domain, one plane) and the primal output f_i (image, central slice) after each
LPD iteration, laid out as

        dual 1  ->  dual 2  ->  dual 3          (top row: h_1, h_2, h_3)
          |      /    |      /    |
        primal 1    primal 2    primal 3        (bottom row: f_1, f_2, f_3)

Run from the repository root:

    python analysis_lpd_steps.py --train_scan MicroPET
    python analysis_lpd_steps.py --train_scan MiniPET --seed 100
    python analysis_lpd_steps.py --train_scan MicroPET --only 3d_unet3d 3d_glm_shift --usetex

Writes outputs/LPD/<scanner tag>/analysis/steps/lpd_steps_<model>.pdf (and .png): one figure
per model, plus lpd_steps_all.pdf with every model as one row pair.

The loop repeats LPD.forward (models/lpd.py) step by step with the model's own _dual,
_primal and _backproject, and checks that the final image equals model(g); if lpd.py has
changed so that they differ, the script stops and says so.

Fonts: labels use Computer Modern (LaTeX's default font, shipped with matplotlib), so the
figures match a standard LaTeX thesis without a LaTeX installation. --usetex renders the
labels with your LaTeX installation instead (exact thesis font, needs latex on the PATH).
Sizes: --width is the figure width in inches (default 6.0, about a full text width); the
fonts are 9 pt, so include the figure at its natural width (\\includegraphics without
scaling, or width=\\linewidth on a ~15 cm text width) to keep them at 9 pt in the thesis.
"""
import argparse
import os
import sys

import numpy as np

sys.path.append(os.getcwd())


# --------------------------------------------------------------------------- #
# Style: LaTeX-like fonts
# --------------------------------------------------------------------------- #
def set_style(usetex=False, size=9):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rc = {"font.size": size, "axes.titlesize": size, "axes.labelsize": size,
          "mathtext.fontset": "cm", "axes.unicode_minus": False, "pdf.fonttype": 42}
    if usetex:
        rc.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})
    else:
        rc.update({"font.family": "serif",
                   "font.serif": ["CMU Serif", "Latin Modern Roman", "Computer Modern Roman", "cmr10",
                                  "DejaVu Serif"]})
    plt.rcParams.update(rc)
    return plt


# --------------------------------------------------------------------------- #
# Intermediate steps
# --------------------------------------------------------------------------- #
def lpd_steps(model, g):
    """Repeat LPD.forward and keep every dual output h_i and primal output f_i.
    g: (1, 1, R, V, P). Returns ([h_1..h_n] each (R, V, P), [f_1..f_n] each (W, D, H), final f)."""
    import torch
    for attr in ("_dual", "_primal", "_backproject", "proj_layer", "projector", "n_iter"):
        if not hasattr(model, attr):
            raise AttributeError(f"LPD model has no '{attr}': models/lpd.py differs from the version this "
                                 f"script was written for; update lpd_steps() to match its forward()")
    with torch.no_grad():
        h = model._dual(0, g)
        f = model._primal(0, model._backproject(h))
        hs, fs = [h], [f]
        sinos, images = [g, h], [f]
        for i in range(1, model.n_iter):
            sinos.append(model.proj_layer(f.float(), model.projector, False))
            h = h + model._dual(i, torch.cat(sinos, dim=1))
            images.append(model._backproject(h))
            f = f + model._primal(i, torch.cat(images, dim=1))
            sinos[-1] = h
            images[-1] = f
            hs.append(h)
            fs.append(f)
        ref = model(g)
    final = f.squeeze(1)
    # GPU runs are not bit-reproducible (atomic adds in the projector, cuDNN algorithm choice, TF32),
    # so the two passes differ by ~1e-4..1e-3; only a difference far above that means the loop differs
    err = float((final - ref).abs().max() / ref.abs().max().clamp_min(1e-12))
    if err > 1e-2:
        raise RuntimeError(f"step-by-step result differs from model(g) (max relative difference {err:.1e}); "
                           f"models/lpd.py has changed, update lpd_steps() to match its forward()")
    print(f"    check against model(g): max relative difference {err:.1e} (GPU numerical noise)")
    to_np = lambda t: t[0, 0].detach().float().cpu().numpy()
    return [to_np(x) for x in hs], [to_np(x) for x in fs]


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def draw_steps(fig, box, sinos, images, title=None, image_vmax=None, image_scale="common",
               plane=None, show_input=True):
    """Draw one model's steps into the rectangle box = (left, bottom, width, height) in figure
    coordinates. sinos: list of (R, V) arrays (one plane of h_i); images: list of (W, H) slices."""
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path

    n = len(sinos)
    x0, y0, bw, bh = box
    fw, fh = fig.get_size_inches()
    col_w = bw / n
    img_w = col_w * 0.62                                   # image panel width (figure fraction)
    img_h = img_w * fw / fh                                # square in inches
    R_, V_ = sinos[0].shape                                # radial bins x views
    sino_h = img_h * R_ / V_                               # true proportions: views across, radial bins down
    gap = img_h * 0.42                                     # vertical gap between the rows
    lab = 0.11 / fh                                        # one label line (figure fraction)
    top = y0 + bh - (lab * 2.0 if title else 0)
    sino_y = top - lab - sino_h
    img_y = sino_y - gap - img_h
    arrow = dict(arrowstyle="-|>", mutation_scale=8, lw=0.8, color="0.15")
    sino_axes, img_axes = [], []

    for i in range(n):
        cx = x0 + (i + 0.5) * col_w
        a = fig.add_axes([cx - img_w / 2, sino_y, img_w, sino_h])
        s = sinos[i]
        lo, hi = np.percentile(s, [1, 99])
        a.imshow(s, cmap="gray", vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")   # box already has R:V proportions
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"dual {i + 1}: $h_{{{i + 1}}}$", pad=3)
        sino_axes.append(a)

        b = fig.add_axes([cx - img_w / 2, img_y, img_w, img_h])
        im = images[i]
        vmax = image_vmax if (image_scale == "common" and image_vmax) else max(float(np.percentile(im, 99.5)), 1e-6)
        b.imshow(im, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        b.set_xticks([]); b.set_yticks([])
        b.set_xlabel(f"primal {i + 1}: $f_{{{i + 1}}}$", labelpad=3)
        img_axes.append(b)

        # dual i -> primal i (down)
        fig.add_artist(FancyArrowPatch((cx, sino_y - 0.004), (cx, img_y + img_h + 0.006),
                                       transform=fig.transFigure, **arrow))

    # primal i -> dual i+1: right, up, right (as in the reference layout)
    for i in range(n - 1):
        xa = x0 + (i + 0.5) * col_w + img_w / 2 + 0.004
        ya = img_y + img_h / 2
        xb = x0 + (i + 1.5) * col_w - img_w / 2 - 0.006
        yb = sino_y + sino_h / 2
        xm = (xa + xb) / 2
        path = Path([(xa, ya), (xm, ya), (xm, yb), (xb, yb)],
                    [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO])
        fig.add_artist(FancyArrowPatch(path=path, transform=fig.transFigure, **arrow))

    if show_input:                                          # measured sinogram g into dual 1
        xb = x0 + 0.5 * col_w - img_w / 2 - 0.006
        yb = sino_y + sino_h / 2
        xa = max(x0 - 0.01, xb - col_w * 0.17)
        fig.add_artist(FancyArrowPatch((xa, yb), (xb, yb), transform=fig.transFigure, **arrow))
        fig.text(xa - 0.004, yb, "$g$", ha="right", va="center")
    if title:
        fig.text(x0 + bw / 2, y0 + bh - lab * 0.3, title, ha="center", va="top", fontweight="bold")
    return img_y - lab * 1.6                                # bottom of this block (figure fraction)


def block_height(n, width, sino_ratio, title=True):
    """Height (inches) of one model's block: image row, sinogram row (R/V of the image width), gap, labels."""
    img_in = width / n * 0.62
    return img_in * (1 + sino_ratio + 0.42) + 0.11 * (1 + 1 + 1.6 + (2.0 if title else 0)) + 0.05


def single_figure(plt, sinos, images, title, width, image_vmax, image_scale):
    n = len(sinos)
    height = block_height(n, width, sinos[0].shape[0] / sinos[0].shape[1], title is not None)
    fig = plt.figure(figsize=(width, height))
    draw_steps(fig, (0.03, 0.0, 0.97, 1.0), sinos, images, title, image_vmax, image_scale)
    return fig


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_scan", default="MicroPET")
    p.add_argument("--slab_rings", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None, help="models (folder or model name)")
    p.add_argument("--seed", type=int, default=100, help="training run per model (default 100)")
    p.add_argument("--weights", default="final", choices=["final", "best"])
    p.add_argument("--noise", type=float, default=0.5, help="Poisson noise level of the input")
    p.add_argument("--noise_seed", type=int, default=0)
    p.add_argument("--plane", type=int, default=None, help="sinogram plane shown (default: central direct plane)")
    p.add_argument("--image_scale", default="common", choices=["common", "each"],
                   help="common: every f_i on 0..max of the true image; each: own scale per panel")
    p.add_argument("--width", type=float, default=6.0, help="figure width in inches")
    p.add_argument("--no_title", action="store_true", help="leave out the model name above each figure")
    p.add_argument("--usetex", action="store_true", help="render labels with LaTeX (exact thesis font)")
    p.add_argument("--force_cpu", action="store_true")
    args = p.parse_args()

    import torch
    from loguru import logger
    import array_api_compat.torch as xp
    from analysis_lpd import display, find_runs, group_models, load_states, poisson_noise, set_labels
    from lpd_training import BLUR_SIGMA_MM, PHANTOM_BOX_MM, build_model
    from utils.scanners import get_scan
    from utils.training_utils import central_direct_plane, get_shepp_logan_sino

    logger.remove(); logger.add(sys.stderr, level="WARNING")
    plt = set_style(args.usetex)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")

    scan = get_scan(args.train_scan, device, args.slab_rings)
    norm_value = float(scan.proj.norm(xp, str(device))) ** 2
    root = f"outputs/LPD/{scan.tag()}"
    out_dir = os.path.join(root, "analysis", "steps")
    os.makedirs(out_dir, exist_ok=True)

    runs = find_runs(root, args.only, {args.seed})
    if not runs:
        sys.exit(f"No runs with seed {args.seed} in {root} (use --seed)")
    models = group_models(runs)
    set_labels(models)

    sino, _, img = get_shepp_logan_sino(scan, device=device, box_mm=PHANTOM_BOX_MM, sigma_mm=BLUR_SIGMA_MM)
    g = poisson_noise(sino, args.noise, args.noise_seed, device)[None, None].float().to(device)
    plane = central_direct_plane(scan) if args.plane is None else args.plane
    depth = img.shape[1]
    vmax = float(img.max())
    print(f"{scan.tag()}: Shepp-Logan, noise {args.noise}, plane {plane}, image slice {depth // 2}; "
          f"{len(models)} models, seed {args.seed}")

    blocks = []
    for m in models:
        _, folder, d = m["members"][0]
        name = display(m["key"], m["exp"])
        model = None
        try:
            model = build_model(m["exp"], scan, norm_value, device).float()
            st = load_states([(folder, m["exp"], d)], args.weights).get(folder)
            if st is None:
                continue
            model.load_state_dict(st["state"], strict=True)
            model.eval()
            hs, fs = lpd_steps(model, g)
            sinos = [h[:, :, plane] for h in hs]                    # (R, V)
            images = [f[:, depth // 2, :] for f in fs]              # (W, H)
            blocks.append((name, sinos, images))
            fig = single_figure(plt, sinos, images, None if args.no_title else name, args.width, vmax,
                                args.image_scale)
            stem = os.path.join(out_dir, f"lpd_steps_{m['key']}")
            fig.savefig(stem + ".pdf"); fig.savefig(stem + ".png", dpi=300)
            plt.close(fig)
            print(f"  {name:28s} -> {stem}.pdf")
        except Exception as e:
            print(f"  {name:28s} FAILED ({type(e).__name__}: {e})")
        finally:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if blocks:                                                      # every model in one figure
        n = len(blocks[0][1])
        s0 = blocks[0][1][0]
        block_h = block_height(n, args.width, s0.shape[0] / s0.shape[1]) + 0.05
        fig = plt.figure(figsize=(args.width, block_h * len(blocks)))
        for k, (name, sinos, images) in enumerate(blocks):
            y = 1 - (k + 1) / len(blocks)
            draw_steps(fig, (0.03, y, 0.97, 1 / len(blocks)), sinos, images, name, vmax, args.image_scale)
        fig.savefig(os.path.join(out_dir, "lpd_steps_all.pdf"))
        plt.close(fig)
        print(f"Saved {os.path.join(out_dir, 'lpd_steps_all.pdf')}")


if __name__ == "__main__":
    main()