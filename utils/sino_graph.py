"""
Sinogram graphs for GLMNetwork, built from a Scanner.
 
Nodes are (view, plane) pairs, flattened view-major to match GLMNetwork.forward:
 
    node(v, p) = v * P + p        # x.permute(0, 3, 4, 1, 2).reshape(B, V * P, C, R)
 
A plane is a ring pair (a, b) with |a - b| <= max_ring_difference; its axial
centre is z_c = (z_a + z_b) / 2.
 
Graph modes
-----------
"local"  views connected to their neighbouring views within the same plane.
         The last view wraps to the first view of the ring-swapped plane with
         edge_flip=True (view phi+pi of plane (a, b) is view phi of plane (b, a),
         mirrored in the radial direction; direct planes swap to themselves).
         If s = 0 is not at the centre of the radial axis, the mirrored row is
         also shifted by `flip_shift` bins; build_graph measures this from the
         LOR geometry (see wrap_shift / check_wrap).
"axial"  "local" + each view connected to the same view in the axially
         neighbouring planes (see `axial` below).
"plane"  each whole plane acts as one node: only the axial edges, with the
         same weight for every view. Aggregation then averages whole plane
         sinograms with their neighbouring planes, and views never mix.
 
Axial neighbours (`axial`)
--------------------------
"shift"       (a, b) <-> (a+1, b+1)          same ring difference, dz = 1 ring
"interleave"  (a, b) <-> (a+1, b), (a, b+1)  ring difference +-1,  dz = 1/2 ring
              (needs max_ring_difference >= 1)
"both"        union of the two
 
Axial edge weight: exp(-dz^2 / (2 sigma^2)), dz = distance between plane
centres in mm, sigma = axial_sigma (default: one ring pitch). With the default,
interleave edges get ~0.88 and shift edges ~0.61.
"""
import math
import warnings
from dataclasses import dataclass
 
import torch
 
from utils.scanners import Scanner
 
MODES = ("local", "axial", "plane")
AXIAL = ("shift", "interleave", "both")
 
 
@dataclass
class SinoGraph:
    edge_index: torch.Tensor   # (2, E) long, [source, target]
    edge_weight: torch.Tensor  # (E,) float
    edge_flip: torch.Tensor    # (E,) bool, True on wrap edges
    num_views: int
    num_planes: int
    mode: str
    flip_shift: int = 0        # radial shift applied after the flip on wrap edges
 
    def as_kwargs(self) -> dict:
        """model(x, **graph.as_kwargs())"""
        return dict(edge_index=self.edge_index, edge_weight=self.edge_weight,
                    edge_flip=self.edge_flip, flip_shift=self.flip_shift)
 
    def summary(self) -> str:
        n = self.num_views * self.num_planes
        deg = torch.bincount(self.edge_index[1], minlength=n)
        w = self.edge_weight
        return (f"SinoGraph[{self.mode}]: {self.num_views} views x {self.num_planes} planes "
                f"= {n} nodes, {self.edge_index.size(1)} edges "
                f"({int(self.edge_flip.sum())} wrap, flip_shift={self.flip_shift}), in-degree {int(deg.min())}-{int(deg.max())}, "
                f"weights {float(w.min()):.3f}-{float(w.max()):.3f}")
 
 
def _swapped_planes(start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    """q[p] = index of the plane with rings (end[p], start[p])."""
    lookup = {(int(a), int(b)): p for p, (a, b) in enumerate(zip(start, end))}
    try:
        return torch.tensor([lookup[(int(b), int(a))] for a, b in zip(start, end)])
    except KeyError as err:
        raise ValueError(f"no ring-swapped partner for plane with rings {err.args[0][::-1]}") from None
 
 
def build_graph(scan: Scanner, mode: str = "local", axial: str = "shift",
                axial_sigma: float = None, flip_shift: int = None) -> SinoGraph:
    """mode: "local" | "axial" | "plane";  axial: "shift" | "interleave" | "both"
    axial_sigma: width (mm) of the axial weight; None = one ring pitch,
                 math.inf = all axial weights 1.
    flip_shift:  radial shift for wrap edges; None = measure it from the
                 scanner's LOR geometry (wrap_shift). Unused in "plane" mode."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if axial not in AXIAL:
        raise ValueError(f"axial must be one of {AXIAL}, got {axial!r}")
 
    ld = scan.lor_desc
    V, P = int(ld.num_views), int(ld.num_planes)
    start = torch.as_tensor(ld.start_plane_index).cpu().long()
    end = torch.as_tensor(ld.end_plane_index).cpu().long()
    p = torch.arange(P)
 
    src, dst, weight, flip = [], [], [], []
 
    def add(a, b, w, f):
        """Add undirected edges a <-> b (1D node-index tensors), weights w (scalar or per edge)."""
        w = torch.as_tensor(w, dtype=torch.float64).expand(a.numel())
        src.extend([a, b]); dst.extend([b, a])
        weight.append(torch.cat([w, w]))
        flip.append(torch.full((2 * a.numel(),), f))
 
    # ---- angular edges within each plane (+ wrap to the ring-swapped plane) ----
    if mode in ("local", "axial"):
        w_view = math.cos(math.pi / V)                       # eq. (5), uniform views over [0, pi)
        v = torch.arange(V - 1)[:, None]
        add((v * P + p).ravel(), ((v + 1) * P + p).ravel(), w_view, False)
        add((V - 1) * P + p, _swapped_planes(start, end), w_view, True)   # wrap: view 0 of plane q[p]
        if flip_shift is None:
            flip_shift = wrap_shift(scan)
 
    # ---- axial edges: same view, neighbouring planes -------------------------
    if mode in ("axial", "plane"):
        ds = start[None, :] - start[:, None]                 # ds[i, j] = start[j] - start[i]
        de = end[None, :] - end[:, None]
        shift = (ds == de) & (ds == 1)                                  # (a, b) -> (a+1, b+1)
        interleave = (ds.abs() <= 1) & (de.abs() <= 1) & (ds + de == 1)  # (a, b) -> (a+1, b) / (a, b+1)
        mask = {"shift": shift, "interleave": interleave, "both": shift | interleave}[axial]
        p1, p2 = torch.nonzero(mask, as_tuple=True)          # one direction; add() mirrors it
        if p1.numel() == 0:
            raise ValueError(f"axial={axial!r} gives no plane pairs for this scanner "
                             "('interleave' needs max_ring_difference >= 1)")
 
        z = torch.as_tensor(scan.scanner.ring_positions).cpu().double()
        zc = 0.5 * (z[start] + z[end])                       # axial centre of each plane (mm)
        sigma = axial_sigma if axial_sigma is not None else float(z.sort().values.diff().median())
        w_pair = torch.exp(-0.5 * ((zc[p1] - zc[p2]) / sigma) ** 2)
 
        v = torch.arange(V)[:, None]
        add((v * P + p1).ravel(), (v * P + p2).ravel(),
            w_pair.expand(V, -1).ravel(), False)             # same weights for every view
 
    dev = scan.scanner.dev
    return SinoGraph(
        edge_index=torch.stack([torch.cat(src), torch.cat(dst)]).to(dev),
        edge_weight=torch.cat(weight).float().to(dev),
        edge_flip=torch.cat(flip).bool().to(dev),
        num_views=V, num_planes=P, mode=mode if mode == "local" else f"{mode}/{axial}",
        flip_shift=int(flip_shift or 0),
    )
 
 
def check_wrap(scan: Scanner, max_shift: int = 4) -> dict:
    """Check the wrap edge against the real LOR geometry.
 
    Pairs bin r of the last view of plane p with bin r + k of the flipped first
    view of the ring-swapped plane q[p], for k in [-max_shift, max_shift], and
    reports the mean distance between LOR midpoints (mm). 'best_shift' is the k
    with the smallest distance; that distance should be close to
    'adjacent_views' (an ordinary view-to-view step).
    """
    ld = scan.lor_desc
    xs, xe = ld.get_lor_coordinates()
    mid = (0.5 * (torch.as_tensor(xs) + torch.as_tensor(xe))).cpu()   # (R, V, P, 3)
    q = _swapped_planes(torch.as_tensor(ld.start_plane_index).cpu(),
                        torch.as_tensor(ld.end_plane_index).cpu())
    last, first = mid[:, -1], mid[:, 0][:, q].flip(0)
    R = mid.shape[0]
    dist = lambda a, b: float((a - b).norm(dim=-1).mean())
    by_shift = {k: round(dist(last[max(0, -k): R - max(0, k)],
                              first[max(0, k): R - max(0, -k)]), 3)
                for k in range(-max_shift, max_shift + 1)}
    best = min(by_shift, key=by_shift.get)
    return dict(best_shift=best, best=by_shift[best],
                adjacent_views=round(dist(mid[:, 1], mid[:, 0]), 3), by_shift=by_shift)
 
 
def wrap_shift(scan: Scanner, max_shift: int = 4) -> int:
    """Radial shift (bins) to apply after the flip on wrap edges."""
    c = check_wrap(scan, max_shift)
    if c["best"] > 1.5 * c["adjacent_views"]:
        warnings.warn(f"wrap edge mismatch: best shift {c['best_shift']} still gives "
                      f"{c['best']} mm vs {c['adjacent_views']} mm for adjacent views; "
                      f"the flip convention may be wrong for this scanner ({c['by_shift']})")
    return c["best_shift"]