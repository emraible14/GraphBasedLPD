"""
Sinogram graphs for GLMNetwork, built from a Scanner.
 
Nodes are (view, plane) pairs, flattened view-major to match GLMNetwork.forward:
 
    node(v, p) = v * P + p        # x.permute(0, 3, 4, 1, 2).reshape(B, V * P, C, R)
 
Graph modes
-----------
"local"  views connected to their neighbouring views within the same plane.
         The last view wraps to the first view of the ring-swapped plane with
         edge_flip=True (view phi+pi of plane (a, b) is view phi of plane (b, a),
         mirrored in the radial direction; direct planes swap to themselves).
"axial"  "local" + each view connected to the same view in the axially
         neighbouring planes (same ring difference, shifted by one ring).
"plane"  each whole plane acts as one node: only the axial edges, with the
         same weight for every view. Aggregation then averages whole plane
         sinograms with their neighbouring planes, and views never mix.
"""
import math
from dataclasses import dataclass
 
import torch
 
from utils.scanners import Scanner
 
MODES = ("local", "axial", "plane")
 
 
@dataclass
class SinoGraph:
    edge_index: torch.Tensor   # (2, E) long, [source, target]
    edge_weight: torch.Tensor  # (E,) float
    edge_flip: torch.Tensor    # (E,) bool, True on wrap edges
    num_views: int
    num_planes: int
    mode: str
 
    def as_kwargs(self) -> dict:
        """model(x, **graph.as_kwargs())"""
        return dict(edge_index=self.edge_index, edge_weight=self.edge_weight,
                    edge_flip=self.edge_flip)
 
    def summary(self) -> str:
        n = self.num_views * self.num_planes
        deg = torch.bincount(self.edge_index[1], minlength=n)
        return (f"SinoGraph[{self.mode}]: {self.num_views} views x {self.num_planes} planes "
                f"= {n} nodes, {self.edge_index.size(1)} edges "
                f"({int(self.edge_flip.sum())} wrap), in-degree {int(deg.min())}-{int(deg.max())}")
 
 
def _swapped_planes(start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    """q[p] = index of the plane with rings (end[p], start[p])."""
    lookup = {(int(a), int(b)): p for p, (a, b) in enumerate(zip(start, end))}
    try:
        return torch.tensor([lookup[(int(b), int(a))] for a, b in zip(start, end)])
    except KeyError as err:
        raise ValueError(f"no ring-swapped partner for plane with rings {err.args[0][::-1]}") from None
 
 
def build_graph(scan: Scanner, mode: str = "local") -> SinoGraph:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
 
    ld = scan.lor_desc
    V, P = int(ld.num_views), int(ld.num_planes)
    start = torch.as_tensor(ld.start_plane_index).cpu().long()
    end = torch.as_tensor(ld.end_plane_index).cpu().long()
    p = torch.arange(P)
 
    src, dst, weight, flip = [], [], [], []
 
    def add(a, b, w, f):
        """Add undirected edges a <-> b (1D tensors of node indices)."""
        src.extend([a, b]); dst.extend([b, a])
        weight.extend([torch.full((2 * a.numel(),), w)])
        flip.extend([torch.full((2 * a.numel(),), f)])
 
    if mode in ("local", "axial"):
        w_view = math.cos(math.pi / V)                       # eq. (5), uniform views over [0, pi)
        v = torch.arange(V - 1)[:, None]
        add((v * P + p).ravel(), ((v + 1) * P + p).ravel(), w_view, False)
        add((V - 1) * P + p, _swapped_planes(start, end), w_view, True)   # wrap: view 0 of plane q[p]
 
    if mode in ("axial", "plane"):
        ds, de = start[None, :] - start[:, None], end[None, :] - end[:, None]
        p1, p2 = torch.nonzero((ds == de) & (ds == 1), as_tuple=True)  # (a, b) -> (a+1, b+1)
        v = torch.arange(V)[:, None]
        add((v * P + p1).ravel(), (v * P + p2).ravel(), 1.0, False)
 
    dev = scan.scanner.dev
    return SinoGraph(
        edge_index=torch.stack([torch.cat(src), torch.cat(dst)]).to(dev),
        edge_weight=torch.cat(weight).float().to(dev),
        edge_flip=torch.cat(flip).bool().to(dev),
        num_views=V, num_planes=P, mode=mode,
    )
 
 
def check_wrap(scan: Scanner) -> dict:
    """Check the wrap/flip convention against the real LOR geometry.
 
    Mean distance between LOR midpoints of the last view of plane p and the
    first view of plane q[p]. 'flip' should be close to 'adjacent_views' and
    much smaller than 'no_flip'; otherwise the flip convention is wrong.
    """
    ld = scan.lor_desc
    xs, xe = ld.get_lor_coordinates()
    mid = (0.5 * (torch.as_tensor(xs) + torch.as_tensor(xe))).cpu()   # (R, V, P, 3)
    q = _swapped_planes(torch.as_tensor(ld.start_plane_index).cpu(),
                        torch.as_tensor(ld.end_plane_index).cpu())
    last, first = mid[:, -1], mid[:, 0][:, q]
    dist = lambda a, b: float((a - b).norm(dim=-1).mean())
    return dict(flip=dist(last, first.flip(0)), no_flip=dist(last, first),
                adjacent_views=dist(mid[:, 1], mid[:, 0]))
 