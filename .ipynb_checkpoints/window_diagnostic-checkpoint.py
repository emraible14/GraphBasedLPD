"""
Window diagnostic: does same-bin message passing + radial convolution already cover
the geometric window between views?

For a target bin r0 in view v0 (one plane, by default the central direct plane), two
radial profiles are compared for each angular offset k (source view v0 + k):

  window   w_k(r) = (A A^T e_{r0,v0})[r, v0 + k]
           which source bins physically share activity with the target bin
           (one row of the data-space normal operator, computed with the real projector)

  network  g_k(r) = | d out[r0, v0] / d in[r, v0 + k] |
           which source bins the dual network actually draws on: its effective
           receptive field (Luo et al. 2016), averaged over a few samples / inits

Coverage = fraction of the window's mass that lies inside the network's central 95%
interval. Coverage close to 1 at every offset the network reaches means same-bin
aggregation + radial convolution already spans the window, and the window mask (K)
is not needed.

Nothing is trained. Run it from the repository root (same place as lpd_training.py).

Usage
-----
    python window_diagnostic.py                                # SmallPET, GUNet-local, random init
    python window_diagnostic.py --model glm                    # GLM-local
    python window_diagnostic.py --scan MiniPET
    python window_diagnostic.py --weights path/to/best_val_weights.pt   # trained LPD or denoiser
    python window_diagnostic.py --weights ... --iteration 2    # dual network of LPD iteration 2

Outputs (in --out, default outputs/WindowDiagnostic/<scanner>_<model>_<mode>/):
    table.txt        the summary table printed to the console
    window_vs_rf.png window (heatmap) vs network 95% interval (cyan bars) per offset
    profiles.npz     raw window rows and network profiles, for your own plots
"""
import argparse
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

from models.glm import GLMNetwork
from models.gunet import GUNet
from models.lpd import GraphDual
from utils.dataset import RandomEllipsoids
from utils.scanners import MiniPETScanner, SmallPETScanner
from utils.sino_graph_2 import build_graph, build_hierarchy
from utils.training_utils import central_direct_plane, seed_everything

# Must match lpd_training.py
GLM_KERNEL, GLM_MODULES = 7, 3
GUNET_FEATURES, GUNET_KERNEL, GUNET_LEVELS, GUNET_MODULES = 32, 5, 3, 2

MASS = 0.95          # central interval used for both window and network profiles
COVERED = 0.90       # mean coverage above this -> "covered"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def central_interval(p: np.ndarray, mass: float = MASS):
    """Bin indices [lo, hi] of the central interval holding `mass` of the profile p."""
    c = np.cumsum(p) / p.sum()
    tail = (1.0 - mass) / 2.0
    lo = int(np.searchsorted(c, tail))
    hi = int(np.searchsorted(c, 1.0 - tail))
    return lo, min(hi, len(p) - 1)


def radial_spacing_mm(scan, view: int, plane: int) -> float:
    """Median perpendicular distance (mm) between neighbouring radial bins in one view."""
    xs, xe = scan.lor_desc.get_lor_coordinates()
    xs = torch.as_tensor(xs)[:, view, plane].double().cpu()
    xe = torch.as_tensor(xe)[:, view, plane].double().cpu()
    ax = [i for i in range(3) if i != scan.SYMMETRY_AXIS]        # transaxial coordinates
    d = (xe - xs)[:, ax]
    d0 = d[0] / d[0].norm()
    n = torch.stack([-d0[1], d0[0]])                             # normal to the LOR direction
    s = (0.5 * (xs + xe))[:, ax] @ n
    return float(s.diff().abs().median())


# --------------------------------------------------------------------------- #
# Window: rows of A A^T
# --------------------------------------------------------------------------- #
@torch.no_grad()
def window_rows(scan, v0: int, p0: int, offsets):
    """W[k][r0, r] = (A A^T e_{r0, v0, p0})[r, v0 + k, p0] for every target bin r0.
    Offset 0 is included (the target view itself)."""
    proj = scan.proj
    R, V, P = proj.out_shape
    dev = scan.scanner.dev
    W = {k: np.zeros((R, R)) for k in offsets}
    for r0 in range(R):
        e = torch.zeros(proj.out_shape, dtype=torch.float32, device=dev)
        e[r0, v0, p0] = 1.0
        y = torch.as_tensor(proj(proj.adjoint(e)))
        for k in offsets:
            W[k][r0] = y[:, v0 + k, p0].double().cpu().numpy()
    return W


# --------------------------------------------------------------------------- #
# Network: effective receptive field
# --------------------------------------------------------------------------- #
def dual_in_channels(i: int) -> int:
    """As in lpd_training.py: 1 channel at iteration 0, then i + 2."""
    return 1 if i == 0 else i + 2


def build_dual(args, scan, device, in_ch: int) -> GraphDual:
    if args.model == "glm":
        graph = build_graph(scan, args.mode, args.axial).to(device)
        net = GLMNetwork(c_in=in_ch, c_out=1, c_hidden=args.glm_hidden,
                         kernel_size=GLM_KERNEL, num_modules=GLM_MODULES,
                         linear_head=True, final_activation=None)
        return GraphDual(net, graph=graph).to(device)
    hier = build_hierarchy(scan, levels=GUNET_LEVELS, mode=args.mode, axial=args.axial,
                           pool_planes=(args.mode != "local")).to(device)
    net = GUNet(in_channels=in_ch, out_channels=1, num_levels=GUNET_LEVELS,
                modules_per_block=GUNET_MODULES, features_start=GUNET_FEATURES,
                kernel_size=GUNET_KERNEL, final_activation=None, checkpointing=False)
    return GraphDual(net, hier=hier).to(device)


def load_weights(dual: GraphDual, path: str, iteration: int):
    """Accepts a bare network state dict (sino_denoising_2.py) or a full LPD
    state dict (lpd_training.py), from which dual_layers.<iteration>.net is taken."""
    sd = torch.load(path, map_location="cpu")
    prefix = f"dual_layers.{iteration}.net."
    if any(k.startswith(prefix) for k in sd):
        sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    dual.net.load_state_dict(sd, strict=True)


def network_profiles(args, scan, device, data_device, v0, p0, r0s, offsets):
    """G[k][i, r] = mean over trials of |d out[r0s[i], v0, p0] / d in[r, v0 + k, p0]|,
    summed over input channels."""
    R = scan.proj.out_shape[0]
    in_ch = dual_in_channels(args.iteration)
    G = {k: np.zeros((len(r0s), R)) for k in offsets}

    ds = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=args.trials,
                          seed=args.seed + 12345, fixed=True)
    for t in range(args.trials):
        seed_everything(args.seed + t, device)
        dual = build_dual(args, scan, device, in_ch)
        if args.weights:
            load_weights(dual, args.weights, args.iteration)
        dual.eval()

        sino = ds[t][0].to(device).float()                       # noisy sinogram (R, V, P)
        x = sino[None, None].repeat(1, in_ch, 1, 1, 1).clone().requires_grad_(True)
        out = dual(x)                                            # (1, 1, R, V, P)
        for i, r0 in enumerate(r0s):
            (g,) = torch.autograd.grad(out[0, 0, r0, v0, p0], x,
                                       retain_graph=(i < len(r0s) - 1))
            g = g[0].abs().sum(0)                                # (R, V, P)
            for k in offsets:
                # all planes share the same transaxial LORs at a given (bin, view), so the
                # angular window is the same in every plane; summing captures paths that
                # reach view v0+k through other planes (plane pooling in 3D GUNet)
                gk = g[:, v0 + k, :].sum(-1) if args.sum_planes else g[:, v0 + k, p0]
                G[k][i] += gk.double().cpu().numpy()
        del dual, out, x
        print(f"  trial {t + 1}/{args.trials} done")
    return {k: v / args.trials for k, v in G.items()}


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def analyse(W, G, r0s, offsets, V):
    rows = []
    for k in offsets:
        if k == 0:
            continue
        # window width over every bin whose LOR hits the image
        widths = []
        for r0 in range(W[k].shape[0]):
            w = W[k][r0]
            if w.sum() > 0:
                lo, hi = central_interval(w)
                widths.append(hi - lo + 1)

        # sampled bins: window reach vs network reach, coverage
        cover, w_reach, n_reach, intervals = [], [], [], []
        influence = []
        for i, r0 in enumerate(r0s):
            w, g, g_self = W[k][r0], G[k][i], G[0][i]
            if w.sum() <= 0:
                intervals.append(None)
                continue
            influence.append(g.sum() / max(g_self.sum(), 1e-30))
            if g.sum() < 1e-6 * max(g_self.sum(), 1e-30):            # network never sees this offset
                intervals.append(None)
                continue
            wlo, whi = central_interval(w)
            glo, ghi = central_interval(g)
            intervals.append((glo, ghi))
            w_reach.append(max(abs(wlo - r0), abs(whi - r0)))
            n_reach.append(min(abs(glo - r0), abs(ghi - r0)) if glo <= r0 <= ghi else 0)
            cover.append(w[glo:ghi + 1].sum() / w.sum())

        if not cover:
            verdict = "not reached by network"
        elif np.mean(cover) >= COVERED:
            verdict = "covered"
        else:
            verdict = "NOT covered -> window K may help"
        rows.append(dict(
            k=k, deg=180.0 * k / V,
            width_med=float(np.median(widths)) if widths else np.nan,
            width_max=float(np.max(widths)) if widths else np.nan,
            w_reach=float(np.max(w_reach)) if w_reach else np.nan,
            n_reach=float(np.min(n_reach)) if n_reach else np.nan,
            influence=float(np.mean(influence)) if influence else 0.0,
            cov_mean=float(np.mean(cover)) if cover else np.nan,
            cov_min=float(np.min(cover)) if cover else np.nan,
            verdict=verdict, intervals=intervals))
    return rows


def format_table(rows, header_lines):
    lines = list(header_lines) + [
        "",
        f"{'offset':>6} {'dphi':>6} | {'window width (bins)':>19} | {'reach needed':>12} "
        f"{'net reach':>9} | {'influence':>9} | {'coverage':>15} | verdict",
        f"{'views':>6} {'deg':>6} | {'median':>9} {'max':>9} | {'(bins, max)':>12} "
        f"{'(bins,min)':>9} | {'vs own':>9} | {'mean':>7} {'min':>7} |",
        "-" * 112,
    ]
    for r in rows:
        lines.append(
            f"{r['k']:>6d} {r['deg']:>6.1f} | {r['width_med']:>9.1f} {r['width_max']:>9.0f} | "
            f"{r['w_reach']:>12.0f} {r['n_reach']:>9.0f} | {r['influence']:>9.2e} | "
            f"{r['cov_mean']:>7.2f} {r['cov_min']:>7.2f} | {r['verdict']}")
    lines += [
        "",
        "window width : central 95% interval of the A A^T row, over all bins hitting the image",
        "reach needed : furthest window edge from the target bin (sampled bins)",
        "net reach    : nearest edge of the network's 95% receptive-field interval (sampled bins)",
        "influence    : network gradient mass at this offset / gradient mass at the target view",
        f"coverage     : window mass inside the network's 95% interval ('covered' if mean >= {COVERED})",
    ]
    return "\n".join(lines)


def plot(W, rows, r0s, path, title):
    n = len(rows)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6), squeeze=False)
    for ax, r in zip(axes[0], rows):
        M = W[r["k"]].copy()
        s = M.sum(1, keepdims=True)
        M = np.divide(M, s, out=np.zeros_like(M), where=s > 0)
        ax.imshow(M, cmap="magma", aspect="auto", interpolation="nearest")
        for r0, iv in zip(r0s, r["intervals"]):
            if iv is not None:
                ax.plot([iv[0], iv[1]], [r0, r0], color="cyan", lw=2)
                ax.plot([r0], [r0], "o", color="cyan", ms=3)
        cov = "n/a" if np.isnan(r["cov_mean"]) else f"{r['cov_mean']:.2f}"
        ax.set_title(f"offset {r['k']} ({r['deg']:.1f} deg)\ncoverage {cov}", fontsize=9)
        ax.set_xlabel("source bin (view v0+k)")
        ax.set_ylabel("target bin (view v0)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scan", default="SmallPET", choices=["SmallPET", "MiniPET"])
    p.add_argument("--model", default="gunet", choices=["gunet", "glm"])
    p.add_argument("--mode", default="local", choices=["local", "axial"])
    p.add_argument("--axial", default="shift", choices=["shift", "interleave", "both"])
    p.add_argument("--glm_hidden", type=int, default=32)
    p.add_argument("--weights", default=None, help="trained LPD or denoiser state dict (default: random init)")
    p.add_argument("--iteration", type=int, default=0, help="LPD iteration whose dual network to load")
    p.add_argument("--offsets", type=int, nargs="*", default=None,
                   help="angular offsets in views (default: GUNet level steps 1,2,4,8 plus 16, 45 and 90 deg)")
    p.add_argument("--view", type=int, default=None, help="target view v0 (default: V//4, rounded to even)")
    p.add_argument("--plane", type=int, default=None, help="plane (default: central direct plane)")
    p.add_argument("--sum_planes", action="store_true",
                   help="network gradient summed over all planes at view v0+k, not only the target plane")
    p.add_argument("--n_bins", type=int, default=9, help="number of target bins sampled for the network")
    p.add_argument("--trials", type=int, default=3, help="samples (and inits, if random) to average over")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force_cpu", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    # Devices, as in lpd_training.py
    if args.force_cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    data_device = torch.device("cpu") if device.type == "mps" else device
    print(f"Using {device} (projector / data on {data_device})")

    scan = (SmallPETScanner if args.scan == "SmallPET" else MiniPETScanner)(data_device)
    R, V, P = scan.proj.out_shape

    v0 = args.view if args.view is not None else (V // 4) // 2 * 2   # even: aligned with GUNet view pairs
    p0 = args.plane if args.plane is not None else central_direct_plane(scan)
    if args.offsets:
        offsets = sorted(set(args.offsets))
    else:
        offsets = sorted({2 ** l for l in range(GUNET_LEVELS + 1)} | {16, V // 4, V // 2})
    offsets = [k for k in offsets if 0 < k and v0 + k < V]
    if not offsets:
        sys.exit("no valid offsets: need 0 < k and view + k < num_views")
    all_offsets = [0] + offsets

    out_dir = args.out or (f"outputs/WindowDiagnostic/{args.scan}_mrd{scan.MAX_RING_DIFFERENCE}_"
                           f"{args.model}_{args.mode}" + ("_trained" if args.weights else "")
                           + ("_allplanes" if args.sum_planes else ""))
    os.makedirs(out_dir, exist_ok=True)

    spacing = radial_spacing_mm(scan, v0, p0)
    print(f"Sinogram R={R}, V={V}, P={P}; target view {v0}, plane {p0}; "
          f"radial spacing ~{spacing:.2f} mm; offsets {offsets}")

    # 1. Window rows of A A^T (one projector pair per radial bin)
    print(f"Computing A A^T rows ({R} forward/back projections)...")
    W = window_rows(scan, v0, p0, all_offsets)

    # Target bins: evenly spread over the bins whose LOR hits the image
    hits = np.where(W[0].sum(1) > 0)[0]
    r0s = sorted(set(int(hits[i]) for i in np.linspace(0, len(hits) - 1, args.n_bins).round().astype(int)))

    # 2. Network effective receptive field
    print(f"Computing network receptive field ({args.model}, {args.mode}, "
          f"{'trained' if args.weights else 'random init'}) for bins {r0s}...")
    G = network_profiles(args, scan, device, data_device, v0, p0, r0s, all_offsets)

    # 3. Compare
    rows = analyse(W, G, r0s, all_offsets, V)
    h = (GLM_KERNEL if args.model == "glm" else GUNET_KERNEL) // 2
    header = [
        f"Window diagnostic: {args.scan} (MRD {scan.MAX_RING_DIFFERENCE}), {args.model.upper()}-{args.mode}, "
        f"{'weights ' + args.weights if args.weights else 'random init'}, LPD iteration {args.iteration}, "
        f"network gradient from {'all planes' if args.sum_planes else 'target plane only'}",
        f"R={R} bins (~{spacing:.2f} mm), V={V} views ({180.0 / V:.2f} deg/view), target view {v0}, plane {p0}",
        f"Radial reach per GLM module (f0 + f1): {2 * h} bins; "
        + (f"per GUNet block: {2 * h * GUNET_MODULES} bins; GUNet level l joins views 2^l apart"
           if args.model == "gunet" else f"whole GLM network: {2 * h * GLM_MODULES} bins"),
    ]
    table = format_table(rows, header)
    print("\n" + table)
    with open(os.path.join(out_dir, "table.txt"), "w") as f:
        f.write(table + "\n")

    plot(W, rows, r0s, os.path.join(out_dir, "window_vs_rf.png"),
         f"{args.scan} {args.model.upper()}-{args.mode}: A A^T window (heatmap, rows normalised) "
         f"vs network 95% receptive field (cyan)")
    np.savez(os.path.join(out_dir, "profiles.npz"),
             offsets=np.array(all_offsets), r0s=np.array(r0s), v0=v0, p0=p0,
             **{f"window_{k}": W[k] for k in all_offsets},
             **{f"network_{k}": G[k] for k in all_offsets})
    print(f"\nSaved table, figure and profiles to {out_dir}")


if __name__ == "__main__":
    main()