"""
Plane-coupling report: tables and figures of which sinogram planes share measured activity
(run from the repository root). The computations live in utils/plane_coupling.py.

    python plane_coupling_report.py                       # SmallPET
    python plane_coupling_report.py --scan MiniPET --max_dz_pitch 3
    python plane_coupling_report.py --scan MiniPETSlab --slab_rings 8
    python plane_coupling_report.py --check_view 6        # does the result depend on the view?
    python plane_coupling_report.py --diag 2              # also the diagonal coupling

Writes outputs/PlaneCoupling/<scanner>_view<v>/: report.txt, coupling_matrix.png,
coupling_by_class.png, coupling_vs_bin.png and masks.npz.

Classes are grouped with sym_class, i.e. exactly as the learned-graph edge types: plane
(a, b) -> (a + da, b + db), merged with its reverse, axial flip and ring swap.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.append(os.getcwd())

from utils.plane_coupling import (DEFAULT_STRIDE, DEFAULT_THRESHOLD, cache_path, default_view,
                                  diag_coupling, load_or_compute, sym_class)
from utils.scanners import MiniPETScanner, MiniPETSlabScanner, SmallPETScanner

THRESHOLDS = (0.01, 0.05, 0.10, 0.20, 0.50)


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #
def loose_mask(pc: dict) -> np.ndarray:
    """Plane pairs p' != p within max_dz range where both LORs hit the image"""
    both = pc["hits"][:, None, :] & pc["hits"][None, :, :]
    return pc["loose"][:, :, None] & both


def geometric_mask(pc: dict, threshold: float = DEFAULT_THRESHOLD, within_loose: bool = True) -> np.ndarray:
    """Plane pairs p' != p inside the loose set where Cn >= threshold"""
    P = pc["Cn"].shape[0]
    m = (pc["Cn"] >= threshold) & ~np.eye(P, dtype=bool)[:, :, None]
    return m & loose_mask(pc) if within_loose else m


# --------------------------------------------------------------------------- #
# Diagonal coupling table
# --------------------------------------------------------------------------- #
def diag_table(scan, max_k: int, max_dz_pitch: float = 4.0, threshold: float = DEFAULT_THRESHOLD,
               cache_dir: str = "outputs/PlaneCoupling/cache") -> str:
    """Report: mean diagonal coupling per (view offset, symmetry class), next to the same-view
    coupling of that class, for the loose plane pairs."""
    pc = load_or_compute(scan, None, cache_dir, max_dz_pitch)
    dc = diag_coupling(scan, max_k, cache_dir=cache_dir)
    a, b, P = pc["a"], pc["b"], len(pc["a"])
    stats = {}                                              # class -> {k: [values]}
    for p in range(P):
        for q in range(P):
            if not pc["loose"][p, q]:
                continue
            key = sym_class(int(a[q] - a[p]), int(b[q] - b[p]))
            both0 = pc["hits"][p] & pc["hits"][q]
            stats.setdefault(key, {}).setdefault(0, []).append(pc["Cn"][p, q][both0])
            for k in range(1, max_k + 1):
                bk = dc["hits"][0][p] & dc["hits"][k][q]
                stats[key].setdefault(k, []).append(dc["Cn"][k - 1, p, q][bk])
    head = " | ".join(f"{'k=' + str(k) + ' mean':>10} {'coupled':>8}" for k in range(max_k + 1))
    L = [f"Diagonal coupling (same bin, views k apart; k=0 = same view), coupled = Cn >= {threshold}",
         f"{'class':>9} | {head}", "-" * (12 + 22 * (max_k + 1))]
    for key in sorted(stats, key=lambda c: (abs(c[0] + c[1]), abs(c[1] - c[0]))):
        cells = []
        for k in range(max_k + 1):
            v = np.concatenate(stats[key][k])
            cells.append(f"{v.mean():>10.3f} {(v >= threshold).mean():>8.1%}")
        L.append(f"{str(key):>9} | " + " | ".join(cells))
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #
def class_name(da: int, db: int) -> str:
    """Determine how planes are related to each other"""
    if da == db:
        return "shift" if da != 0 else "self"
    if da + db == 0:
        return "same a+b"
    if abs(da + db) == 1 and abs(da) <= 1 and abs(db) <= 1:
        return "interleave"
    return "other"


def class_table(pc: dict, threshold: float = DEFAULT_THRESHOLD) -> list:
    """One row per connection class (da, db) inside the loose set."""
    a, b, zc, Cn, hits, loose = pc["a"], pc["b"], pc["zc"], pc["Cn"], pc["hits"], pc["loose"]
    P = len(a)
    groups = {}
    for p in range(P):
        for q in range(P):
            if loose[p, q]:
                groups.setdefault(sym_class(int(a[q] - a[p]), int(b[q] - b[p])), []).append((p, q))
    rows = []
    for (da, db), pairs in groups.items():
        vals = np.concatenate([Cn[p, q][hits[p] & hits[q]] for p, q in pairs])
        dsum, ddiff = da + db, db - da
        rows.append(dict(
            da=da, db=db, name=class_name(da, db), n_pairs=len(pairs) // 2 if (da, db) != (0, 0) else len(pairs),
            dz=float(np.mean([abs(zc[q] - zc[p]) for p, q in pairs])),
            cross=("parallel" if ddiff == 0 else f"{abs(dsum / ddiff):.2f}"),
            mean=float(vals.mean()) if vals.size else 0.0,
            p95=float(np.percentile(vals, 95)) if vals.size else 0.0,
            frac=float((vals >= threshold).mean()) if vals.size else 0.0))
    return sorted(rows, key=lambda r: (r["dz"], -r["mean"]))


def threshold_table(pc: dict) -> list:
    """For several thresholds, how large the geometric mask would be
    candidates per node, the fraction of the loose set kept, and the number of plane pairs. 
    Outside loose counts coupled pairs that the ±2-pitch range would wrongly exclude."""
    loose = loose_mask(pc)
    nodes = pc["hits"].sum()
    n_loose = loose.sum()
    rows = []
    for t in THRESHOLDS:
        g = geometric_mask(pc, t)
        outside = geometric_mask(pc, t, within_loose=False) & ~loose & \
            (pc["hits"][:, None, :] & pc["hits"][None, :, :])
        rows.append(dict(t=t, per_node=float(g.sum() / max(nodes, 1)),
                         frac_loose=float(g.sum() / max(n_loose, 1)),
                         pairs=int(g.any(-1).sum() // 2), outside=int(outside.any(-1).sum() // 2)))
    return rows


def format_report(pc: dict, threshold: float, view_check: str = None) -> str:
    P, _, R = pc["C"].shape
    L = [f"Plane coupling: {pc['scanner']} (MRD {pc['mrd']}), view {pc['view']}, "
         f"{P} planes x {R} bins, ring pitch {pc['pitch']:.2f} mm",
         f"Loose set: |dz| <= {pc['max_dz']:.2f} mm, {loose_mask(pc).sum() / max(pc['hits'].sum(), 1):.1f} "
         f"candidates per (plane, bin) on average",
         f"Batching check (stride {pc['stride']}): max relative difference {pc['batch_error']:.1e}"]
    if view_check:
        L.append(view_check)
    L += ["", f"Connection classes (plane (a,b) -> (a+da, b+db)); 'coupled' = Cn >= {threshold}",
          f"{'da':>3} {'db':>3}  {'type':<11} {'pairs':>5} {'dz mm':>6} {'cross':>8} | "
          f"{'mean Cn':>8} {'95th pct':>8} {'coupled':>8}",
          "-" * 78]
    for r in class_table(pc, threshold):
        L.append(f"{r['da']:>3} {r['db']:>3}  {r['name']:<11} {r['n_pairs']:>5} {r['dz']:>6.2f} "
                 f"{r['cross']:>8} | {r['mean']:>8.3f} {r['p95']:>8.3f} {r['frac']:>8.1%}")
    L += ["", "Threshold choice for the geometric mask",
          f"{'thresh':>7} | {'candidates/node':>15} {'of loose':>9} {'plane pairs':>11} {'outside loose':>13}",
          "-" * 64]
    for r in threshold_table(pc):
        L.append(f"{r['t']:>7.2f} | {r['per_node']:>15.2f} {r['frac_loose']:>9.1%} "
                 f"{r['pairs']:>11d} {r['outside']:>13d}")
    L += ["",
          "Cn       : overlap of the two LORs' voxel footprints, 1 = same voxels, 0 = none",
          "cross    : |d(a+b) / d(b-a)| = where thin LORs would cross, as a fraction of the half",
          "           detector chord (0 = chord midpoint, 1 = at the detector; 'parallel' = never)",
          "coupled  : fraction of (pair, bin) combinations with Cn >= threshold",
          "outside loose : plane pairs coupled somewhere but excluded by max_dz (should be 0)"]
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_all(pc: dict, threshold: float, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, b, zc, Cn, hits = pc["a"], pc["b"], pc["zc"], pc["Cn"], pc["hits"]
    P, _, R = Cn.shape
    order = np.lexsort((b - a, zc))                                 # sort planes by z, then tilt
    labels = [f"{a[p]},{b[p]}" for p in order]
    hit_bins = np.where(hits.any(0))[0]
    r_mid = int(hit_bins[len(hit_bins) // 2])
    r_edge = int(hit_bins[int(0.1 * (len(hit_bins) - 1))])

    # 1. plane x plane matrices at a central and an edge bin
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, r, name in zip(axes, (r_mid, r_edge), ("central", "edge")):
        M = Cn[:, :, r][np.ix_(order, order)].copy()
        np.fill_diagonal(M, np.nan)
        im = ax.imshow(M, cmap="magma", vmin=0, vmax=max(np.nanmax(M), 1e-6))
        ax.set_title(f"{name} bin r={r}: off-diagonal coupling Cn")
        step = max(1, P // 20)
        ax.set_xticks(range(0, P, step)); ax.set_xticklabels(labels[::step], rotation=90, fontsize=7)
        ax.set_yticks(range(0, P, step)); ax.set_yticklabels(labels[::step], fontsize=7)
        ax.set_xlabel("plane (a,b), sorted by z"); ax.set_ylabel("plane (a,b)")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "coupling_matrix.png"), dpi=200); plt.close(fig)

    # 2. mean coupling per class
    rows = [r for r in class_table(pc, threshold) if (r["da"], r["db"]) != (0, 0)]
    colours = {"shift": "tab:blue", "interleave": "tab:orange", "same a+b": "tab:green", "other": "tab:gray"}
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(rows)), 4))
    x = np.arange(len(rows))
    ax.bar(x, [r["mean"] for r in rows], color=[colours[r["name"]] for r in rows])
    ax.scatter(x, [r["p95"] for r in rows], color="k", marker="_", s=120, label="95th percentile")
    ax.set_xticks(x); ax.set_xticklabels([f"({r['da']},{r['db']})\n{r['dz']:.1f}mm" for r in rows], fontsize=7)
    ax.set_ylabel("Cn (mean over pairs and bins)")
    ax.set_title("Coupling per connection class (colour: shift / interleave / same a+b / other)")
    ax.axhline(threshold, color="r", ls="--", lw=0.8, label=f"threshold {threshold}")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "coupling_by_class.png"), dpi=200); plt.close(fig)

    # 3. coupling vs radial bin for the main classes
    fig, ax = plt.subplots(figsize=(7, 4))
    for r in rows[:8]:
        da, db = r["da"], r["db"]
        prof = np.full(R, np.nan)
        num, cnt = np.zeros(R), np.zeros(R)
        for p in range(P):
            for q in range(P):
                if pc["loose"][p, q] and sym_class(int(a[q] - a[p]), int(b[q] - b[p])) == (da, db):
                    m = hits[p] & hits[q]
                    num[m] += Cn[p, q, m]; cnt[m] += 1
        prof[cnt > 0] = num[cnt > 0] / cnt[cnt > 0]
        ax.plot(prof, label=f"({da},{db}) {r['name']}")
    ax.set_xlabel("radial bin"); ax.set_ylabel("mean Cn"); ax.legend(fontsize=7)
    ax.set_title("Coupling across the detector")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "coupling_vs_bin.png"), dpi=200); plt.close(fig)


# --------------------------------------------------------------------------- #
# Script
# --------------------------------------------------------------------------- #
def main():

    p = argparse.ArgumentParser()
    p.add_argument("--scan", default="SmallPET", choices=["SmallPET", "MiniPET", "MiniPETSlab"])
    p.add_argument("--slab_rings", type=int, default=8)
    p.add_argument("--mrd", type=int, default=None, help="SmallPET max ring difference override")
    p.add_argument("--view", type=int, default=None)
    p.add_argument("--check_view", type=int, default=None, help="second view to compare against")
    p.add_argument("--max_dz_pitch", type=float, default=2.0, help="loose set range, in ring pitches")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    p.add_argument("--cache_dir", default="outputs/PlaneCoupling/cache")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--force_cpu", action="store_true")
    p.add_argument("--diag", type=int, default=0,
                   help="also report the diagonal coupling (views 1..diag apart, same bin)")
    args = p.parse_args()

    if args.force_cpu or not torch.cuda.is_available():
        device = torch.device("cpu")                      # parallelproj: CUDA or CPU (MPS falls back)
    else:
        device = torch.device("cuda")
    print(f"Projector on {device}")
    if args.scan == "SmallPET":
        scan = SmallPETScanner(device, args.mrd) if args.mrd is not None else SmallPETScanner(device)
    elif args.scan == "MiniPETSlab":
        scan = MiniPETSlabScanner(device, num_rings=args.slab_rings)
    else:
        scan = MiniPETScanner(device)

    view = default_view(scan) if args.view is None else args.view
    if args.recompute:
        path = cache_path(scan, view, args.cache_dir)
        if os.path.exists(path):
            os.remove(path)
        diag_path = os.path.join(args.cache_dir, f"{scan.tag()}_view{default_view(scan)}_diag{args.diag}.npz")
        if args.diag and os.path.exists(diag_path):
            os.remove(diag_path)
    print(f"Computing plane coupling for view {view}...")
    pc = load_or_compute(scan, view, args.cache_dir, args.max_dz_pitch, args.stride, progress=True)

    view_check = None
    if args.check_view is not None:
        print(f"Computing view {args.check_view} for comparison...")
        pc2 = load_or_compute(scan, args.check_view, args.cache_dir, args.max_dz_pitch, args.stride, progress=True)
        both = pc["hits"][:, None, :] & pc["hits"][None, :, :] & pc2["hits"][:, None, :] & pc2["hits"][None, :, :]
        d = np.abs(pc["Cn"] - pc2["Cn"])[both]
        m1, m2 = geometric_mask(pc, args.threshold), geometric_mask(pc2, args.threshold)
        agree = float((m1 == m2)[both].mean())
        view_check = (f"View check ({view} vs {args.check_view}): max |dCn| {d.max():.3f}, "
                      f"mean {d.mean():.4f}; geometric masks agree on {agree:.1%} of entries")

    out_dir = (f"outputs/PlaneCoupling/{scan.tag()}_view{view}")
    os.makedirs(out_dir, exist_ok=True)
    report = format_report(pc, args.threshold, view_check)
    if args.diag:
        print(f"Computing diagonal coupling (views 1..{args.diag} apart)...")
        report += "\n\n" + diag_table(scan, args.diag, args.max_dz_pitch, args.threshold, args.cache_dir)
    print("\n" + report)
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.write(report + "\n")
    plot_all(pc, args.threshold, out_dir)
    np.savez(os.path.join(out_dir, "masks.npz"), Cn=pc["Cn"], hits=pc["hits"],
             loose=loose_mask(pc), geometric=geometric_mask(pc, args.threshold),
             threshold=args.threshold, a=pc["a"], b=pc["b"], zc=pc["zc"], view=view)
    print(f"\nSaved report, figures and masks to {out_dir}")


if __name__ == "__main__":
    main()