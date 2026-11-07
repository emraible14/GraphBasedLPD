"""
Plane coupling: which sinogram planes share measured activity at the same view and bin?

For one view v and every plane p and radial bin r:

    C[p, p', r] = (A A^T e_{r, v, p})[r, v, p']

i.e. backproject the single LOR (r, v, p), forward project, and read bin r of view v in
every plane p'. C is the overlap between the two LORs' voxel footprints. It is normalised
symmetrically,

    Cn[p, p', r] = C[p, p', r] / sqrt(C[p, p, r] C[p', p', r])     in [0, 1],

so Cn = 1 means the two LORs see the same voxels and 0 means they share none. The
projector handles the oblique tilt, voxel interpolation and polygon geometry.

Candidate sets for the plane gates (same view, same bin, p' != p):
    loose     |z_c(p) - z_c(p')| <= max_dz            (no geometry)
    geometric loose AND Cn[p, p', r] >= threshold    (per bin)

Connection classes: plane (a, b) -> (a + da, b + db), with (da, db) and (-da, -db)
merged. (1, 1) = shift, (1, 0) / (0, 1) = interleave, (1, -1) = same a + b.

Use as a library (the plane-gate module loads the cached result):

    from utils.plane_coupling import load_or_compute
    pc = load_or_compute(scan)               # dict of numpy arrays, cached on disk
    mask = geometric_mask(pc, threshold=0.05)

or as a script (from the repository root), which also writes the report and figures:

    python utils/plane_coupling.py                       # SmallPET
    python utils/plane_coupling.py --scan MiniPET --max_dz_pitch 3
    python utils/plane_coupling.py --check_view 6        # does the result depend on the view?

The learned-graph experiments (lpd_training.py) take their candidate plane pairs from
plane_candidates(): "loose" by distance only, "geometric" by distance AND coupling.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.append(os.getcwd())

from utils.scanners import Scanner, MiniPETScanner, MiniPETSlabScanner, SmallPETScanner

THRESHOLDS = (0.01, 0.05, 0.10, 0.20, 0.50)
DEFAULT_THRESHOLD = 0.05
DEFAULT_STRIDE = 6          # impulses per projection: every 6th bin (~7 mm apart on SmallPET)


# --------------------------------------------------------------------------- #
# Computation
# --------------------------------------------------------------------------- #
def default_view(scan) -> int:
    V = scan.proj.out_shape[1]
    return (V // 4) // 2 * 2          # same default as window_diagnostic.py


def plane_rings(scan):
    """Get geometry of each plane from LOR descriptor"""
    ld = scan.lor_desc

    # Ring indices (a, b)
    a = torch.as_tensor(ld.start_plane_index).cpu().numpy().astype(int)
    b = torch.as_tensor(ld.end_plane_index).cpu().numpy().astype(int)

    # axial centre z_c (mm) of every plane
    z = torch.as_tensor(scan.scanner.ring_positions).cpu().double().numpy()
    z_c = 0.5 * (z[a] + z[b])

    # ring pitch (mm)
    pitch = float(np.median(np.diff(np.sort(z))))

    return a, b, z_c, pitch


@torch.no_grad()
def _aat_plane(scan, view: int, plane: int, bins) -> np.ndarray:
    """(A A^T e)[bins, view, :] for unit impulses at (bins, view, plane), all at once.
    Returns (len(bins), P)."""
    proj = scan.proj

    # Make a sinogram that is zero everywhere except a 1 at (bins, view, plane)
    e = torch.zeros(proj.out_shape, dtype=torch.float32, device=scan.scanner.dev)
    e[bins, view, plane] = 1.0

    # Backproject to get image of single LOR, then forward project that to get LOR overlap in sinogram
    y = torch.as_tensor(proj(proj.adjoint(e)))

    # return overlaps between all planes at bins, view
    return y[bins, view, :].double().cpu().numpy()


def compute_plane_coupling(scan: Scanner, view: int = None, stride: int = DEFAULT_STRIDE,
                           verify: bool = True, progress: bool = True) -> dict:
    """Fill C[p, p', r] for one view. Impulses are placed in every `stride`-th bin of one plane
    per projection pair: bins that far apart are parallel LORs that share no voxels, so
    they do not contaminate each other. With verify=True, one plane is also computed one
    bin at a time and the maximum difference is reported."""
    R, V, P = scan.proj.out_shape

    # default to view quarter of the way around
    view = (V // 4) // 2 * 2 if view is None else view

    C = np.zeros((P, P, R))
    t0 = time.time()
    for p in range(P):
        for o in range(stride):
            # e.g. 0, 6, 12, ... then 1, 7, 13 ... if stride = 6
            rs = np.arange(o, R, stride)
            C[p, :, rs] = _aat_plane(scan, view, p, rs)           # (len(rs), P)
        if progress and (p + 1) % max(1, P // 10) == 0:
            print(f"  plane {p + 1}/{P}  ({time.time() - t0:.0f} s)")

    # check to verify stride speedup doesn't cause contamination in one oblique plane
    err = None
    if verify:
        a, b, _, _ = plane_rings(scan)
        oblique = np.where(a != b)[0]
        pv = int(oblique[len(oblique) // 2]) if oblique.size else P // 2
        ref = np.stack([_aat_plane(scan, view, pv, [r])[0] for r in range(R)], axis=1)   # (P, R)
        err = float(np.abs(ref - C[pv]).max() / max(np.abs(ref).max(), 1e-30))
        msg = f"  batching check on plane {pv}: max relative difference {err:.1e}"
        if err > 1e-3:
            msg += f"  -> WARNING: impulses contaminate each other, increase --stride (now {stride})"
        print(msg)
    return dict(C=C, view=view, stride=stride, batch_error=err)


def build_result(scan, raw: dict, max_dz_pitch: float) -> dict:
    """Bundles C, Cn, the plane geometry, and hits and loos masks into one dictionary"""
    a, b, zc, pitch = plane_rings(scan)
    C = raw["C"]

    # Normalize raw numbers in C to get correlation between two LOR footprints
    # Cn[p, p', r] = C[p, p', r] / sqrt(C[p, p, r] C[p', p', r])
    # 1 where identical footprints, 0 where no shared voxels
    d = np.einsum("ppr->pr", C)                                     # (P, R) self-coupling
    den = np.sqrt(d[:, None, :] * d[None, :, :])
    Cn = np.divide(C, den, out=np.zeros_like(C), where=den > 0)

    Cn = 0.5 * (Cn + Cn.transpose(1, 0, 2))                         # remove numerical asymmetry
    P = C.shape[0]

    # (P, R) LOR hits the image
    hits = d > 0

    # loose = plane pairs whose centres are within ±2 ring pitches (±4 mm), excluding a plane with itself.
    max_dz = max_dz_pitch * pitch
    loose = (np.abs(zc[:, None] - zc[None, :]) <= max_dz + 1e-9) & ~np.eye(P, dtype=bool)

    return dict(C=C, Cn=Cn, hits=hits, loose=loose, a=a, b=b, zc=zc, pitch=pitch,
                max_dz=max_dz, view=raw["view"], stride=raw["stride"],
                batch_error=np.nan if raw["batch_error"] is None else raw["batch_error"],
                scanner=type(scan).__name__, mrd=int(scan.MAX_RING_DIFFERENCE))


# --------------------------------------------------------------------------- #
# Masks and cache (used by the plane-gate module)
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


def cache_path(scan, view: int, cache_dir: str) -> str:
    # scan.tag() also tells MiniPETSlab ring counts apart (e.g. MiniPETSlabScanner8_mrd0)
    return os.path.join(cache_dir, f"{scan.tag()}_view{view}.npz")


def load_or_compute(scan, view: int = None, cache_dir: str = "outputs/PlaneCoupling/cache",
                    max_dz_pitch: float = 2.0, stride: int = DEFAULT_STRIDE, progress: bool = False) -> dict:
    """Coupling for one view, from the cache if present. max_dz_pitch only affects the
    loose set, so it is recomputed from the cached C rather than stored in the key."""
    view = default_view(scan) if view is None else view
    path = cache_path(scan, view, cache_dir)
    if os.path.exists(path):
        d = np.load(path)
        raw = dict(C=d["C"], view=int(d["view"]), stride=int(d["stride"]),
                   batch_error=float(d["batch_error"]))
    else:
        raw = compute_plane_coupling(scan, view, stride, verify=True, progress=progress)
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, C=raw["C"], view=raw["view"], stride=raw["stride"],
                 batch_error=np.nan if raw["batch_error"] is None else raw["batch_error"])
    return build_result(scan, raw, max_dz_pitch)


def plane_candidates(scan, kind: str, max_dz_pitch: float = 4.0, threshold: float = DEFAULT_THRESHOLD,
                     min_frac: float = 0.5, cache_dir: str = "outputs/PlaneCoupling/cache"):
    """Candidate plane pairs for the learned graph (utils.sino_graph.build_learned_graph).
    A GLM node is a whole detector row, so an edge connects all bins of two planes at once:
    the mask is per plane pair, not per bin.

    kind="loose" (or "grid"): pairs within |dz| <= max_dz_pitch ring pitches, no geometry
    kind="geometric": loose AND coupled (Cn >= threshold) at >= min_frac of the bins
                      where both LORs hit the image (reference view, see default_view)
    Returns (pairs (P, P) bool, symmetric, empty diagonal; one-line description)."""
    pc = load_or_compute(scan, None, cache_dir, max_dz_pitch)
    pairs = pc["loose"].copy()
    info = f"plane candidates [{kind}]: |dz| <= {max_dz_pitch:g} pitches ({pc['max_dz']:.2f} mm)"
    if kind == "geometric":
        both = pc["hits"][:, None, :] & pc["hits"][None, :, :]
        coupled = ((pc["Cn"] >= threshold) & both).sum(-1) / np.maximum(both.sum(-1), 1)
        pairs &= coupled >= min_frac
        info += f", coupled (Cn >= {threshold:g}) at >= {min_frac:.0%} of bins"
    elif kind not in ("loose", "grid"):
        raise ValueError(f"kind must be 'loose', 'geometric' or 'grid', got {kind!r}")
    return pairs, info + f": {int(pairs.sum()) // 2} plane pairs"


# --------------------------------------------------------------------------- #
# Diagonal coupling: different view AND different plane, same bin
# --------------------------------------------------------------------------- #
DIAG_STRIDE = 12     # LORs at different views cross: impulses must be further apart than the
                     # angular window (~9 bins at 2 views apart on SmallPET), checked by verify


@torch.no_grad()
def _aat_plane_views(scan, view: int, plane: int, bins, out_views) -> np.ndarray:
    """Like _aat_plane, but reads several views: (A A^T e)[bins, out_views, :] for unit
    impulses at (bins, view, plane). Returns (len(out_views), len(bins), P)."""
    proj = scan.proj
    e = torch.zeros(proj.out_shape, dtype=torch.float32, device=scan.scanner.dev)
    e[bins, view, plane] = 1.0
    y = torch.as_tensor(proj(proj.adjoint(e)))
    return np.stack([y[bins, v, :].double().cpu().numpy() for v in out_views])


def diag_coupling(scan, max_k: int, view: int = None, cache_dir: str = "outputs/PlaneCoupling/cache",
                  stride: int = DIAG_STRIDE, verify: bool = True) -> dict:
    """Coupling between LOR (r, view, p) and LOR (r, view + k, q), k = 1..max_k (same bin).

        Cn[k-1, p, q, r] = C_k[p, q, r] / sqrt(C_self(view)[p, r] * C_self(view + k)[q, r])

    Each LOR is normalised by its own self-coupling (computed in its own view), so Cn is in
    [0, 1] as for the same-view coupling. Cached on disk. Returns dict(Cn, hits_v, hits_vk)."""
    R, V, P = scan.proj.out_shape
    view = default_view(scan) if view is None else view
    if view + max_k >= V:
        raise ValueError(f"view {view} + {max_k} is past the last view {V - 1}")
    path = os.path.join(cache_dir, f"{scan.tag()}_view{view}_diag{max_k}.npz")
    if os.path.exists(path):
        C = np.load(path)["C"]
    else:
        out_views = [view + k for k in range(1, max_k + 1)]
        C = np.zeros((max_k, P, P, R))
        for p in range(P):
            for o in range(stride):
                rs = np.arange(o, R, stride)
                C[:, p, :, rs] = _aat_plane_views(scan, view, p, rs, out_views).transpose(1, 0, 2)
        if verify:                                   # batching check, as in compute_plane_coupling
            a, b, _, _ = plane_rings(scan)
            oblique = np.where(a != b)[0]
            pv = int(oblique[len(oblique) // 2]) if oblique.size else P // 2
            ref = np.stack([_aat_plane_views(scan, view, pv, [r], out_views)[:, 0] for r in range(R)], axis=-1)
            err = float(np.abs(ref - C[:, pv]).max() / max(np.abs(ref).max(), 1e-30))
            msg = f"  diagonal batching check on plane {pv}: max relative difference {err:.1e}"
            if err > 1e-3:
                msg += f"  -> WARNING: impulses contaminate each other, increase stride (now {stride})"
            print(msg)
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, C=C)

    # self-couplings of every LOR in its own view (same-view coupling, cached per view)
    selfs = [np.einsum("ppr->pr", load_or_compute(scan, view + k, cache_dir)["C"]) for k in range(max_k + 1)]
    Cn = np.zeros_like(C)
    for k in range(1, max_k + 1):
        den = np.sqrt(selfs[0][:, None, :] * selfs[k][None, :, :])
        Cn[k - 1] = np.divide(C[k - 1], den, out=np.zeros_like(den), where=den > 0)
    return dict(Cn=Cn, hits=[s > 0 for s in selfs])


def sym_class(da: int, db: int):
    """(da, db) up to the axial flip (-da, -db) and the ring swap (db, da), as the edge types
    of utils.sino_graph.build_learned_graph."""
    return max((da, db), (-da, -db), (db, da), (-db, -da))


def diag_candidates(scan, kind: str, diag_views: int, max_dz_pitch: float = 4.0,
                    threshold: float = DEFAULT_THRESHOLD, min_frac: float = 0.5,
                    cache_dir: str = "outputs/PlaneCoupling/cache"):
    """Candidate diagonal edges for build_learned_graph: one (P, P) bool mask per view offset
    k = 1..diag_views, [p, q] = connect (view v, plane p) to (view v + k, plane q), p != q.
    kind="loose" / "grid": the loose plane pairs (distance only) at every k
    kind="geometric":     loose AND diagonal coupling Cn >= threshold at >= min_frac of bins
    Returns (list of masks, one-line description)."""
    pc = load_or_compute(scan, None, cache_dir, max_dz_pitch)
    near = pc["loose"]
    if kind in ("loose", "grid"):
        masks = [near.copy() for _ in range(diag_views)]
        info = f"diagonal candidates [{kind}]: loose plane pairs at views 1..{diag_views} apart"
    elif kind == "geometric":
        dc = diag_coupling(scan, diag_views, cache_dir=cache_dir)
        masks = []
        for k in range(1, diag_views + 1):
            both = dc["hits"][0][:, None, :] & dc["hits"][k][None, :, :]
            coupled = ((dc["Cn"][k - 1] >= threshold) & both).sum(-1) / np.maximum(both.sum(-1), 1)
            masks.append(near & (coupled >= min_frac))
        info = (f"diagonal candidates [geometric]: views 1..{diag_views} apart, "
                f"coupled (Cn >= {threshold:g}) at >= {min_frac:.0%} of bins")
    else:
        raise ValueError(f"kind must be 'loose', 'geometric' or 'grid', got {kind!r}")
    counts = ", ".join(f"k={k + 1}: {int(m.sum())}" for k, m in enumerate(masks))
    return masks, info + f": ordered plane pairs per view offset ({counts})"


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


def canonical(da: int, db: int):
    return max((da, db), (-da, -db))


def class_table(pc: dict, threshold: float = DEFAULT_THRESHOLD) -> list:
    """One row per connection class (da, db) inside the loose set."""
    a, b, zc, Cn, hits, loose = pc["a"], pc["b"], pc["zc"], pc["Cn"], pc["hits"], pc["loose"]
    P = len(a)
    groups = {}
    for p in range(P):
        for q in range(P):
            if loose[p, q]:
                groups.setdefault(canonical(int(a[q] - a[p]), int(b[q] - b[p])), []).append((p, q))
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
                if pc["loose"][p, q] and canonical(int(a[q] - a[p]), int(b[q] - b[p])) == (da, db):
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