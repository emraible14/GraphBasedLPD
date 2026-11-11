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

This module holds the computations used by the learned-graph experiments and their analysis:
    plane_candidates()   candidate plane pairs: "loose" (distance only) or "geometric"
                         (distance AND coupling), for lpd_training.py
    diag_candidates()    candidate diagonal edges (other view AND other plane)
    window_matrices()    geometric window matrices for K-mapped long-range edges
    load_or_compute(), diag_coupling()   the cached coupling arrays behind them

Edge classes: plane (a, b) -> (a + da, b + db), merged under the scanner symmetries
(sym_class): (1, 1) = shift, (1, 0) = interleave, (1, -1) = same a + b.

The report (tables, figures, view check) is a separate script, plane_coupling_report.py:

    python plane_coupling_report.py                       # SmallPET
    python plane_coupling_report.py --scan MiniPET --max_dz_pitch 3
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.append(os.getcwd())

from utils.scanners import Scanner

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
# Cache
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Window matrices for K-mapped long-range edges (views far apart, same plane)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def window_matrices(scan, k: int, view: int = None, cache_dir: str = "outputs/PlaneCoupling/cache",
                    rel_tol: float = 1e-3):
    """Fixed message matrices for edges between views k apart (same plane):

        K_fwd (R, R): message from view v to view v + k
        K_bwd (R, R): message from view v + k to view v
        rows = target bin, columns = source bin, each row sums to 1

    From one block of A A^T in the central direct plane: B[r, r'] = coupling between bin r of
    the reference view and bin r' of the view k further. Its non-zero pattern is the
    geometric window; values below rel_tol x max are removed. Target bins whose window is
    empty (LOR misses the image) keep their own bin. One bin per projection (LORs at
    different views cross, so impulses cannot be batched). Cached on disk."""
    R, V, P = scan.proj.out_shape
    if not 0 < k <= V // 2:
        raise ValueError(f"k must be in 1..{V // 2} (views beyond half a turn wrap), got {k}")
    view = default_view(scan) if view is None else view
    if view + k >= V:
        view = 0
    a, b, _, _ = plane_rings(scan)
    direct = np.where(a == b)[0]
    plane = int(direct[len(direct) // 2])
    path = os.path.join(cache_dir, f"{scan.tag()}_window_view{view}_k{k}.npz")
    if os.path.exists(path):
        B = np.load(path)["B"]
    else:
        B = np.zeros((R, R))
        for r in range(R):
            e = torch.zeros(scan.proj.out_shape, dtype=torch.float32, device=scan.scanner.dev)
            e[r, view, plane] = 1.0
            y = torch.as_tensor(scan.proj(scan.proj.adjoint(e)))
            B[r] = y[:, view + k, plane].double().cpu().numpy()
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, B=B)
    B = np.where(B < rel_tol * B.max(), 0.0, B)

    def rownorm(M):
        s = M.sum(1, keepdims=True)
        out = np.divide(M, s, out=np.zeros_like(M), where=s > 0)
        empty = np.where(s[:, 0] == 0)[0]
        out[empty, empty] = 1.0                       # no window: fall back to the same bin
        return out.astype(np.float32)

    return rownorm(B.T), rownorm(B)                   # K_fwd: target = view + k; K_bwd: target = view