"""
Thesis figures (data, scanners, MiniPET-3 gaps, wrap edges).

Parts (all by default, or pick some with flags):
    --sl          Shepp-Logan: true central slice, after the blur, clean sinogram (central
                  direct plane), sinogram with Poisson noise (--sl_noise, default 0.5)
                                                                 -> sl_phantom_<scanner>
    --ellipsoids  20 training phantoms (PooledEllipsoids as in lpd_training.py, epoch 0,
                  with augmentation) in a --grid rows x cols grid      -> ellipsoids_<scanner>
    --scanners    one figure per scanner in --scanners: (a) transaxial view with the detector
                  ring, the image FOV and the LORs of two views, (b) axial side view with the
                  direct planes and the oblique planes from the central ring, coloured by ring
                  difference, (c) michelogram (which ring pairs are planes; for oblique planes
                  the a + b groups that the SG-UNet pools together)    -> scanner_<scanner>
    --gaps        MiniPET-3 measured sinogram: one plane, zoom on the cross-hatching, the gap
                  mask (bins empty in >= half of the planes), the plane resized to the
                  projector grid as used by the networks                -> minipet_gaps
    --wrap        wrap edges: (a) the last and the first view are (almost) the same LORs with
                  the radial axis reversed, (b) sinogram of line sources continued past 180
                  degrees with the flipped first views, without and with the radial shift,
                  (c) mean LOR distance across the wrap edge for every shift (check_wrap)
                                                                 -> wrap_edges_<scanner>

All drawings use the scanner's own LOR coordinates (lor_desc.get_lor_coordinates), so they
show the real geometry. Saved as PDF (vector, for LaTeX) and PNG in --out.

Usage (from the project root)
    python thesis_figures.py
    python thesis_figures.py --scanners --scanners_list MicroPET MiniPET
    python thesis_figures.py --sl --ellipsoids --scan MicroPET
    python thesis_figures.py --gaps --mouse_sino sino40min.sino.mnc --mouse_plane 17
    python thesis_figures.py --wrap --scan MiniPET
"""
import argparse
import os
import sys
import traceback
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator

sys.path.append(os.getcwd())

TEXTWIDTH = 6.3                       # inches, ~16 cm text width
CMAP = "bone"
RD_COLOURS = {0: "#52514e", 1: "#eb6834", 2: "#2a78d6", 3: "#1baf7a", 4: "#a8411a"}
VIEW_COLOURS = ("#eb6834", "#2a78d6")
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "legend.fontsize": 8, "savefig.bbox": "tight", "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def to_np(x, dtype=float):
    if isinstance(x, np.ndarray):
        return x.astype(dtype)
    import torch
    return torch.as_tensor(x).detach().cpu().numpy().astype(dtype)


def save(fig, name, args):
    os.makedirs(args.out, exist_ok=True)
    for fmt in args.formats:
        path = os.path.join(args.out, f"{name}.{fmt}")
        fig.savefig(path)
        print(f"  saved {path}")
    plt.close(fig)


def sino_axes(ax, title):
    ax.set_title(title)
    ax.set_xlabel("view")
    ax.set_ylabel("radial bin")


def img_axes(ax, title):
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def geometry(scan):
    """LOR coordinates (R, V, P, 3), ring pairs of the planes, ring positions and the axis
    layout (which coordinate is axial) of a scanner."""
    ld = scan.lor_desc
    xs, xe = ld.get_lor_coordinates()
    xs, xe = to_np(xs), to_np(xe)                                     # (R, V, P, 3)
    start, end = to_np(ld.start_plane_index, int), to_np(ld.end_plane_index, int)
    rings = to_np(scan.scanner.ring_positions)
    pts = np.concatenate([xs.reshape(-1, 3), xe.reshape(-1, 3)])
    n_unique = [len(np.unique(np.round(pts[:, i], 2))) for i in range(3)]
    z = int(np.argmin(n_unique))                                      # axial: one value per ring
    tr = [i for i in range(3) if i != z]
    centre = pts[:, tr].mean(0)
    radius = float(np.linalg.norm(pts[:, tr] - centre, axis=1).max())
    return dict(xs=xs, xe=xe, start=start, end=end, rings=rings, z=z, tr=tr, centre=centre,
                radius=radius, mrd=int(np.abs(end - start).max()))


def central_plane(g):
    """Direct plane of the central ring."""
    direct = np.nonzero(g["start"] == g["end"])[0]
    return int(direct[len(direct) // 2])


def partner(g, p):
    """Ring-swapped plane of p: (a, b) -> (b, a); direct planes are their own partner."""
    lookup = {(a, b): i for i, (a, b) in enumerate(zip(g["start"], g["end"]))}
    return lookup[(g["end"][p], g["start"][p])]


def draw_lor(ax, g, r, v, p, **kw):
    a = g["xs"][r, v, p][g["tr"]] - g["centre"]
    b = g["xe"][r, v, p][g["tr"]] - g["centre"]
    return ax.plot([a[0], b[0]], [a[1], b[1]], **kw)


def ring_endpoints(ax, g, p):
    ends = np.concatenate([g["xs"][:, :, p][..., g["tr"]].reshape(-1, 2),
                           g["xe"][:, :, p][..., g["tr"]].reshape(-1, 2)]) - g["centre"]
    ends = np.unique(np.round(ends, 3), axis=0)
    ax.scatter(ends[:, 0], ends[:, 1], s=0.6, c="#0b0b0b", lw=0, zorder=3)


# --------------------------------------------------------------------------- #
# 1. Shepp-Logan
# --------------------------------------------------------------------------- #
def fig_sl(scan, args, device):
    import torch
    from lpd_training import BLUR_SIGMA_MM, PHANTOM_BOX_MM
    from utils.training_utils import blur_mm, central_direct_plane, get_shepp_logan_sino
    gen = torch.Generator(device=device).manual_seed(args.seed)
    sino, noisy, img = get_shepp_logan_sino(scan, device, device, noise_level=args.sl_noise, generator=gen,
                                            box_mm=PHANTOM_BOX_MM, sigma_mm=BLUR_SIGMA_MM)
    img_b = blur_mm(img, scan.VOXEL_SIZE, BLUR_SIGMA_MM)
    d, p = img.shape[1] // 2, central_direct_plane(scan)
    img, img_b = to_np(img)[:, d, :], to_np(img_b)[:, d, :]
    sino, noisy = to_np(sino)[:, :, p], to_np(noisy)[:, :, p]

    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 1.9), gridspec_kw=dict(width_ratios=[1, 1, 1.35, 1.35]))
    vmax, smax = float(img.max()), float(sino.max())
    axes[0].imshow(img, cmap=CMAP, vmin=0, vmax=vmax); img_axes(axes[0], "(a) Phantom")
    axes[1].imshow(img_b, cmap=CMAP, vmin=0, vmax=vmax)
    img_axes(axes[1], f"(b) Blurred ($\\sigma$ = {BLUR_SIGMA_MM:g} mm)")
    axes[2].imshow(sino, cmap=CMAP, vmin=0, vmax=smax, aspect="auto"); sino_axes(axes[2], "(c) Sinogram")
    axes[3].imshow(noisy, cmap=CMAP, vmin=0, vmax=smax, aspect="auto")
    sino_axes(axes[3], f"(d) Poisson noise, $\\nu$ = {args.sl_noise:g}")
    axes[3].set_ylabel("")
    fig.tight_layout(w_pad=0.8)
    save(fig, f"sl_phantom_{scan.tag()}", args)


# --------------------------------------------------------------------------- #
# 2. Training ellipsoids
# --------------------------------------------------------------------------- #
def fig_ellipsoids(scan, args, device):
    from lpd_training import BLUR_SIGMA_MM, NOISE_INTERVAL, PHANTOM_BOX_MM, POOL_SIZE
    from utils.pooled_dataset import PooledEllipsoids, load_or_make_pool
    rows, cols = args.grid
    n = rows * cols
    path = f"data/pool_{scan.tag()}_box{PHANTOM_BOX_MM:g}mm_train_s{args.data_seed}.pt"
    if not os.path.exists(path):
        print(f"  {path} not found: generating the training pool (one-off, as lpd_training.py)")
    pool = load_or_make_pool(path, POOL_SIZE, tuple(scan.proj.in_shape), seed=args.data_seed,
                             voxel_size=scan.VOXEL_SIZE, box_mm=PHANTOM_BOX_MM)
    ds = PooledEllipsoids(pool, scan.proj, device, n, noise_interval=NOISE_INTERVAL,
                          blur_sigma_mm=BLUR_SIGMA_MM, seed=args.seed)
    ds.set_epoch(0)
    slices = []
    for i in range(n):
        vol = to_np(ds[i][2])                                             # (W, D, H) training target
        d = int(vol.sum(axis=(0, 2)).argmax()) if args.ell_slice == "max" else vol.shape[1] // 2
        slices.append(vol[:, d, :])
    vmax = max(float(s.max()) for s in slices)

    fig, axes = plt.subplots(rows, cols, figsize=(TEXTWIDTH, TEXTWIDTH * rows / cols * 1.02), squeeze=False)
    for ax, s in zip(axes.ravel(), slices):
        im = ax.imshow(s, cmap=CMAP, vmin=0, vmax=vmax)
        img_axes(ax, "")
    fig.subplots_adjust(wspace=0.04, hspace=0.04, right=0.9)
    cax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
    fig.colorbar(im, cax=cax).set_label("activity (a.u.)")
    save(fig, f"ellipsoids_{scan.tag()}", args)


# --------------------------------------------------------------------------- #
# 3. Scanners: transaxial view, axial side view, michelogram
# --------------------------------------------------------------------------- #
def fig_scanner(scan, args):
    g = geometry(scan)
    R, V, P = g["xs"].shape[:3]
    N, mrd = len(g["rings"]), g["mrd"]
    p0 = central_plane(g)
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.5), gridspec_kw=dict(width_ratios=[1, 1.35, 1]))

    # (a) transaxial: detector ring, image FOV, LORs of two views
    ax = axes[0]
    ring_endpoints(ax, g, p0)
    step = max(1, R // 12)
    for v, col in zip((0, V // 4), VIEW_COLOURS):
        for r in range(0, R, step):
            draw_lor(ax, g, r, v, p0, color=col, lw=0.6)
    W, _, H = (int(s) for s in scan.proj.in_shape)
    vox = [float(v) for v in scan.VOXEL_SIZE]
    hw, hh = W * vox[0] / 2, H * vox[2] / 2
    ax.add_patch(Rectangle((-hw, -hh), 2 * hw, 2 * hh, fill=False, ls="--", lw=0.7, ec="#52514e"))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(a) Transaxial view")
    ax.legend(handles=[Line2D([], [], color=VIEW_COLOURS[0], lw=1, label="view 0 (0°)"),
                       Line2D([], [], color=VIEW_COLOURS[1], lw=1, label=f"view {V // 4} ({180 * (V // 4) / V:.0f}°)"),
                       Line2D([], [], color="#52514e", ls="--", lw=0.7, label="image FOV")],
              loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, ncol=1)

    # (b) axial side view: central radial bin of view 0, every direct plane + the oblique fan
    ax = axes[1]
    rc, z, tr, c = R // 2, g["z"], g["tr"], g["centre"]
    u = g["xe"][rc, 0, p0][tr] - g["xs"][rc, 0, p0][tr]
    u /= np.linalg.norm(u)                                              # transaxial LOR direction
    t = lambda x: float(np.dot(x[tr] - c, u))
    a0 = N // 2
    dt = abs(t(g["xs"][rc, 0, p0]))
    pitch = float(np.median(np.diff(np.sort(g["rings"])))) if N > 1 else 1.0
    for zr in g["rings"]:
        for sgn in (-1, 1):
            ax.add_patch(Rectangle((zr - 0.42 * pitch, sgn * dt - (0.06 * dt if sgn > 0 else 0)),
                                   0.84 * pitch, 0.06 * dt, color="#0b0b0b", lw=0))
    seen = set()
    for p in range(P):
        a, b = int(g["start"][p]), int(g["end"][p])
        fan = a == a0
        if a != b and not fan:
            continue
        s, e = g["xs"][rc, 0, p], g["xe"][rc, 0, p]
        k = abs(b - a)
        lab = f"ring difference ±{k}" if k else "direct planes"
        ax.plot([s[z], e[z]], [t(s), t(e)], color=RD_COLOURS.get(k, "#0b0b0b"),
                lw=1.1 if fan else 0.5, alpha=1 if fan else 0.6,
                label=None if lab in seen else lab, zorder=3 if fan else 2)
        seen.add(lab)
    ax.set_xlabel("axial position (mm)"); ax.set_ylabel("transaxial (mm)")
    ax.set_title(f"(b) Axial view (MRD {mrd})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.4), frameon=False, ncol=2 if mrd else 1)

    # (c) michelogram
    ax = axes[2]
    d = g["end"] - g["start"]
    ms = (0.42 * 120 / N) ** 2
    if mrd:                                                             # a + b groups (SG-UNet plane pooling)
        for sm in np.unique(g["start"] + g["end"]):
            m = np.nonzero(g["start"] + g["end"] == sm)[0]
            if len(m) > 1:
                o = m[np.argsort(g["start"][m])]
                ax.plot(g["start"][o], g["end"][o], color="#b9b8b4", lw=0.6, zorder=1)
    for k in sorted(set(np.abs(d))):
        m = np.abs(d) == k
        ax.scatter(g["start"][m], g["end"][m], s=ms, c=RD_COLOURS.get(int(k), "#0b0b0b"), lw=0, zorder=2)
    ax.set_xlim(-0.7, N - 0.3); ax.set_ylim(-0.7, N - 0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("ring a"); ax.set_ylabel("ring b")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True)); ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_title(f"(c) Michelogram ({P} planes)")
    if mrd:
        ax.legend(handles=[Line2D([], [], color="#b9b8b4", lw=0.8, label="same a + b (pooled)")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.4), frameon=False)
    fig.tight_layout(w_pad=1.2)
    save(fig, f"scanner_{scan.tag()}", args)


# --------------------------------------------------------------------------- #
# 4. MiniPET-3 gaps (cross-hatching)
# --------------------------------------------------------------------------- #
def fig_gaps(args):
    import nibabel as nib
    import torch
    import torchvision.transforms.functional as TF
    data = np.asarray(nib.load(args.mouse_sino).get_fdata())              # (planes, radial, views)
    p = args.mouse_plane
    plane = data[p]
    R, V = plane.shape
    gap = (np.abs(data) <= 1e-3).mean(axis=0) >= 0.5                       # as mouse_slice.load_gap_mask
    resized = TF.resize(torch.as_tensor(data, dtype=torch.float32), [111, 210])[p].numpy()
    r0, r1, c0, c1 = args.zoom if args.zoom else (R // 2 - 25, R // 2 + 25, 0, 50)
    vmax = float(np.percentile(plane, 99.5))

    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 1.95), gridspec_kw=dict(width_ratios=[1.2, 1, 1.2, 1.2]))
    axes[0].imshow(plane, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")
    axes[0].add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, ec="#eb6834", lw=1))
    sino_axes(axes[0], f"(a) Measured, plane {p}")
    axes[1].imshow(plane[r0:r1, c0:c1], cmap=CMAP, vmin=0, vmax=vmax, extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5))
    sino_axes(axes[1], "(b) Zoom")
    for s in axes[1].spines.values():
        s.set_visible(True); s.set_color("#eb6834")
    axes[2].imshow(~gap, cmap="gray", aspect="auto")
    sino_axes(axes[2], f"(c) Gaps ({100 * gap.mean():.1f}% of bins)")
    axes[3].imshow(resized, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")
    sino_axes(axes[3], "(d) Resized to 111 × 210")
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.tight_layout(w_pad=0.6)
    save(fig, "minipet_gaps", args)


# --------------------------------------------------------------------------- #
# 5. Wrap edges
# --------------------------------------------------------------------------- #
def line_source_sinogram(scan, device):
    """Sinogram of three line sources parallel to the scanner axis (they appear in every
    plane as clean sinusoids)."""
    import torch
    W, D, H = (int(s) for s in scan.proj.in_shape)
    img = torch.zeros((W, D, H), device=device)
    for fx, fy in ((0.22, 0.0), (-0.08, 0.27), (0.05, -0.32)):
        i, j = int(W / 2 + fx * W), int(H / 2 + fy * H)
        img[i - 1:i + 2, :, j - 1:j + 2] = 1.0
    return to_np(scan.proj(img))                                             # (R, V, P)


def continued(sino_q, k, n):
    """First n views of the partner plane, flipped radially and shifted by k bins:
    out[r] = flip(view)[r + k], as the wrap edge pairs bin r with flipped bin r + k."""
    flipped = sino_q[::-1, :n]
    R = flipped.shape[0]
    out = np.full_like(flipped, np.nan)
    if k >= 0:
        out[:R - k] = flipped[k:]
    else:
        out[-k:] = flipped[:R + k]
    return out


def fig_wrap(scan, args, device, sino=None, wrap=None):
    if wrap is None:
        from utils.sino_graph import check_wrap
        wrap = check_wrap(scan)
    if sino is None:
        sino = line_source_sinogram(scan, device)
    g = geometry(scan)
    R, V, P = g["xs"].shape[:3]
    p = central_plane(g)
    q = partner(g, p)
    kb = int(wrap["best_shift"])
    by = wrap["by_shift"]

    fig = plt.figure(figsize=(TEXTWIDTH, 2.7))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1, 1.45, 0.95], hspace=0.55, wspace=0.42)

    # (a) last view vs first view: same LORs, radial axis reversed
    ax = fig.add_subplot(gs[:, 0])
    ring_endpoints(ax, g, p)
    step = max(1, R // 10)
    for r in range(0, R, step):
        draw_lor(ax, g, r, V - 1, p, color=VIEW_COLOURS[0], lw=0.5, alpha=0.6)
        draw_lor(ax, g, r, 0, q, color=VIEW_COLOURS[1], lw=0.5, alpha=0.6, ls="--")
    r_hl = R // 4
    draw_lor(ax, g, r_hl, V - 1, p, color=VIEW_COLOURS[0], lw=1.6)
    m = R - 1 - r_hl - kb
    if 0 <= m < R:
        draw_lor(ax, g, m, 0, q, color=VIEW_COLOURS[1], lw=1.6, ls="--")
    mid = 0.5 * (g["xs"] + g["xe"])[..., g["tr"]] - g["centre"]
    for v, pl, col in ((V - 1, p, VIEW_COLOURS[0]), (0, q, VIEW_COLOURS[1])):
        u = g["xe"][R // 2, v, pl][g["tr"]] - g["xs"][R // 2, v, pl][g["tr"]]
        u = u / np.linalg.norm(u) * 0.62 * g["radius"]                 # LOR directions of the two views are
        a, b = mid[R // 8, v, pl] + u, mid[R - 1 - R // 8, v, pl] + u   # opposite: arrows on opposite sides       # direction of increasing bin
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=col, lw=1.2, zorder=4))
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(a) Last and first view")
    ax.legend(handles=[Line2D([], [], color=VIEW_COLOURS[0], lw=1.2, label=f"view {V - 1}"),
                       Line2D([], [], color=VIEW_COLOURS[1], lw=1.2, ls="--", label="view 0"),
                       Line2D([], [], color="#0b0b0b", marker=r"$\rightarrow$", ls="", ms=9,
                              label="increasing radial bin")],
              loc="upper center", bbox_to_anchor=(0.5, 0.02), frameon=False)

    # (b) sinogram continued past 180 degrees with the flipped first views
    n = max(4, min(args.seam_views, V // 4))
    ks = sorted({0, kb}) if kb != 0 else [0, 1]
    last = sino[:, V - n:, p]
    vmax = float(np.nanmax(sino[:, :, p]))
    for i, k in enumerate(ks):
        ax = fig.add_subplot(gs[i, 1])
        ext = np.concatenate([last, continued(sino[:, :, q], k, n)], axis=1)
        ax.imshow(ext, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest",
                  extent=(V - n - 0.5, V + n - 0.5, R - 0.5, -0.5))
        ax.axvline(V - 0.5, color="#eb6834", lw=0.9, ls="--")
        ok = "correct" if k == kb else "wrong"
        ax.set_title(f"({'b' if i == 0 else 'c'}) shift {k} ({ok}): {by.get(k, float('nan')):.2f} mm", fontsize=8.5)
        ax.set_ylabel("radial bin")
        if i == len(ks) - 1:
            ax.set_xlabel(f"view (≥ {V}: flipped views of the partner plane)")
        else:
            ax.set_xticklabels([])

    # (d) mean LOR distance across the wrap edge per shift
    ax = fig.add_subplot(gs[:, 2])
    ks_all = sorted(by)
    ax.plot(ks_all, [by[k] for k in ks_all], color="#2a78d6", marker="o", ms=3.5, lw=1.2)
    ax.axhline(wrap["adjacent_views"], color="#52514e", ls="--", lw=0.8)
    ax.text(ks_all[-1], wrap["adjacent_views"] * 1.08 + 0.02 * max(by.values()), "adjacent views",
            ha="right", va="bottom", fontsize=7.5, color="#52514e")
    ax.plot([kb], [by[kb]], marker="o", ms=6, mfc="none", mec="#eb6834", mew=1.3)
    ax.set_xlabel("radial shift (bins)"); ax.set_ylabel("mean LOR distance (mm)")
    ax.set_title("(d) Wrap-edge mismatch")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    save(fig, f"wrap_edges_{scan.tag()}", args)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for part in ("sl", "ellipsoids", "scanners", "gaps", "wrap"):
        parser.add_argument(f"--{part}", action="store_true")
    parser.add_argument("--scan", default="MiniPET", help="scanner for --sl, --ellipsoids and --wrap")
    parser.add_argument("--scanners_list", nargs="+", default=["MicroPET", "MiniPET"])
    parser.add_argument("--slab_rings", type=int, default=12)
    parser.add_argument("--sl_noise", type=float, default=0.5)
    parser.add_argument("--grid", type=int, nargs=2, default=[5, 4], metavar=("ROWS", "COLS"))
    parser.add_argument("--ell_slice", default="central", choices=["central", "max"],
                        help="axial slice of each phantom: central, or the one with the most activity")
    parser.add_argument("--data_seed", type=int, default=0, help="phantom pool seed (as lpd_training.py)")
    parser.add_argument("--seed", type=int, default=1, help="training seed (augmentation / noise)")
    parser.add_argument("--mouse_sino", default="sino40min.sino.mnc")
    parser.add_argument("--mouse_plane", type=int, default=17)
    parser.add_argument("--zoom", type=int, nargs=4, default=None, metavar=("R0", "R1", "V0", "V1"),
                        help="zoom window (radial rows, views) for --gaps")
    parser.add_argument("--seam_views", type=int, default=20, help="views shown on each side of the wrap")
    parser.add_argument("--out", default="figures/thesis")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    args = parser.parse_args()

    parts = [p for p in ("sl", "ellipsoids", "scanners", "gaps", "wrap") if getattr(args, p)] or \
            ["sl", "ellipsoids", "scanners", "gaps", "wrap"]

    import torch
    from loguru import logger
    from utils.scanners import get_scan
    logger.remove(); logger.add(sys.stderr, level="WARNING")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run(label, fn):
        print(f"[{label}]")
        try:
            fn()
        except Exception:
            print(f"  FAILED:\n{traceback.format_exc()}")

    scan = None
    if any(p in parts for p in ("sl", "ellipsoids", "wrap")):
        scan = get_scan(args.scan, device, args.slab_rings)
    if "sl" in parts:
        run("Shepp-Logan", lambda: fig_sl(scan, args, device))
    if "ellipsoids" in parts:
        run("training ellipsoids", lambda: fig_ellipsoids(scan, args, device))
    if "scanners" in parts:
        for name in args.scanners_list:
            run(f"scanner {name}", lambda name=name: fig_scanner(get_scan(name, device, args.slab_rings), args))
    if "gaps" in parts:
        if os.path.exists(args.mouse_sino):
            run("MiniPET-3 gaps", lambda: fig_gaps(args))
        else:
            print(f"[MiniPET-3 gaps] {args.mouse_sino} not found, skipped")
    if "wrap" in parts:
        run("wrap edges", lambda: fig_wrap(scan, args, device))
    print(f"Done: figures in {args.out}")