
"""
Sinogram graphs for GLMNetwork / GUNet, built from a Scanner.
 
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
 
Hierarchy (for GUNet)
---------------------
build_hierarchy(scan, levels, ...) returns one graph per level plus the
node assignment between levels:
  views   always pooled in neighbouring pairs (2k, 2k+1) -> k (angular mashing);
          an odd view count leaves the last view as a single-view cluster.
          Coarse view angle = mean of its members.
  planes  pool_planes=False: unchanged at every level.
          pool_planes=True: michelogram-style mashing. First level with oblique
          planes: group ring pairs by a + b (same axial centre, like SSRB / span
          mashing). Otherwise (and at later levels): pair neighbouring planes in z,
          single-plane cluster if the count is odd. Coarse planes contain both
          (a, b) and (b, a), so they are their own wrap partner, and coarse axial
          edges join neighbouring planes in z with the same Gaussian weight.
The radial axis is never pooled, so flip_shift is the same at every level.

Learned graph (build_learned_graph, GLM only)
---------------------------------------------
A candidate graph whose edge weights are learned during training instead of set by hand.
Every edge has a type, and every type one learned weight (models/glm.py LearnedEdgeWeights):
  ("view", k)            same plane, views k apart (k = 1..angular_range), wrap included
  ("plane", da, db)      same view, plane (a, b) <-> (a+da, b+db), candidate plane pairs only
  ("diag", k, da, db)    views k apart AND plane (a, b) -> (a+da, b+db) (k = 1..diag_views;
                         used for MRD 0 scanners)
  ("view_K", k)          long-range: same plane, views k apart (k > angular_range), message
                         mapped through the geometric window K (edge_kmap / kmats)
  ("view_far", k)        the same long-range edges, passed bin-to-bin (control)
Edges that a symmetry of the scanner maps onto each other share a type: reversing the edge,
the axial flip (da, db) -> (-da, -db), and the ring swap (da, db) -> (db, da) (plane (a, b)
at view phi is plane (b, a) at phi + pi). So e.g. interleave (1, 0) and (0, 1) are one type,
and "next view, plane up" and "next view, plane down" are one type.
Edge weights are 1 in edge_weight; GraphAggregate multiplies them by the learned type weight
and recomputes the GCN normalisation every forward.
"""
import math
import warnings
from dataclasses import dataclass, replace 
 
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
    edge_type: torch.Tensor = None   # (E,) long, learned graphs only: type of each edge
    type_keys: list = None           # type_keys[t] = what edge type t is, e.g. ("view", 3)
    edge_kmap: torch.Tensor = None   # (E,) long, K-mapped edges: index into kmats, -1 = bin-to-bin
    kmats: torch.Tensor = None       # (M, R, R) float, message matrices of the K-mapped edges

    @property
    def num_nodes(self) -> int:
        return self.num_views * self.num_planes

    def as_kwargs(self) -> dict:
        """model(x, **graph.as_kwargs())"""
        kw = dict(edge_index=self.edge_index, edge_weight=self.edge_weight,
                  edge_flip=self.edge_flip, flip_shift=self.flip_shift)
        if self.edge_type is not None:          # learned graph (GLMNetwork with edge_weights)
            kw["edge_type"] = self.edge_type
        if self.edge_kmap is not None:          # K-mapped long-range edges
            kw["edge_kmap"], kw["kmats"] = self.edge_kmap, self.kmats
        return kw
 
    def summary(self) -> str:
        deg = torch.bincount(self.edge_index[1], minlength=self.num_nodes)
        w = self.edge_weight
        wr = f"{float(w.min()):.3f}-{float(w.max()):.3f}" if w.numel() else "n/a"
        learned = f", {len(self.type_keys)} learned edge types" if self.type_keys is not None else ""
        return (f"SinoGraph[{self.mode}]: {self.num_views} views x {self.num_planes} planes "
                f"= {self.num_nodes} nodes, {self.edge_index.size(1)} edges "
                f"({int(self.edge_flip.sum())} wrap, flip_shift={self.flip_shift}), "
                f"in-degree {int(deg.min())}-{int(deg.max())}, weights {wr}{learned}")
    
    def to(self, device) -> "SinoGraph":
        return replace(self, edge_index=self.edge_index.to(device),
                       edge_weight=self.edge_weight.to(device),
                       edge_flip=self.edge_flip.to(device),
                       edge_type=None if self.edge_type is None else self.edge_type.to(device),
                       edge_kmap=None if self.edge_kmap is None else self.edge_kmap.to(device),
                       kmats=None if self.kmats is None else self.kmats.to(device))
 
 
# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _swapped_planes(start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    """q[p] = index of the plane with rings (end[p], start[p])."""
    lookup = {(int(a), int(b)): p for p, (a, b) in enumerate(zip(start, end))}
    try:
        return torch.tensor([lookup[(int(b), int(a))] for a, b in zip(start, end)])
    except KeyError as err:
        raise ValueError(f"no ring-swapped partner for plane with rings {err.args[0][::-1]}") from None
 
 
def _gauss(dz: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-0.5 * (dz / sigma) ** 2)
 
 
def _ring_pair_axial(start, end, zc, axial: str, sigma: float):
    """Axial plane pairs (one direction) between ring-pair planes, with weights."""
    ds = start[None, :] - start[:, None]                 # ds[i, j] = start[j] - start[i]
    de = end[None, :] - end[:, None]
    shift = (ds == de) & (ds == 1)                                  # (a, b) -> (a+1, b+1)
    interleave = (ds.abs() <= 1) & (de.abs() <= 1) & (ds + de == 1)  # (a, b) -> (a+1, b) / (a, b+1)
    mask = {"shift": shift, "interleave": interleave, "both": shift | interleave}[axial]
    p1, p2 = torch.nonzero(mask, as_tuple=True)
    if p1.numel() == 0:
        raise ValueError(f"axial={axial!r} gives no plane pairs for this scanner "
                         "('interleave' needs max_ring_difference >= 1)")
    return p1, p2, _gauss(zc[p1] - zc[p2], sigma)
 
 
def _chain_axial(zc: torch.Tensor, sigma: float):
    """Axial pairs (one direction) between neighbouring planes in z (coarse levels)."""
    order = torch.argsort(zc)
    p1, p2 = order[:-1], order[1:]
    return p1, p2, _gauss(zc[p2] - zc[p1], sigma)
 
 
def _make_graph(angles, q, axial_edges, mode, flip_shift, dev, label) -> SinoGraph:
    """Build a SinoGraph from view angles (V,), wrap partners q (P,) and
    axial pairs (p1, p2, w) or None."""
    V, P = angles.numel(), q.numel()
    p = torch.arange(P)
    src, dst, weight, flip = [], [], [], []
 
    def add(a, b, w, f):
        """Add undirected edges a <-> b (1D node-index tensors), weights w (scalar or per edge)."""
        w = torch.as_tensor(w, dtype=torch.float64).expand(a.numel())
        src.extend([a, b]); dst.extend([b, a])
        weight.append(torch.cat([w, w]))
        flip.append(torch.full((2 * a.numel(),), f))
 
    # ---- angular edges within each plane (+ wrap to the partner plane) --------
    if mode in ("local", "axial"):
        v = torch.arange(V - 1)[:, None]
        w_view = torch.cos(angles[1:] - angles[:-1])          # eq. (5), cos(delta phi)
        add((v * P + p).ravel(), ((v + 1) * P + p).ravel(),
            w_view[:, None].expand(V - 1, P).ravel(), False)
        w_wrap = math.cos(float(angles[0] + math.pi - angles[-1]))
        add((V - 1) * P + p, q, w_wrap, True)                 # wrap: view 0 of plane q[p]
 
    # ---- axial edges: same view, neighbouring planes -------------------------
    if mode in ("axial", "plane") and axial_edges is not None and axial_edges[0].numel():
        p1, p2, w_pair = axial_edges
        v = torch.arange(V)[:, None]
        add((v * P + p1).ravel(), (v * P + p2).ravel(),
            w_pair.expand(V, -1).ravel(), False)              # same weights for every view
 
    if src:
        edge_index = torch.stack([torch.cat(src), torch.cat(dst)])
        edge_weight, edge_flip = torch.cat(weight), torch.cat(flip)
    else:                                                     # e.g. a single coarse plane in "plane" mode
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight, edge_flip = torch.zeros(0), torch.zeros(0, dtype=torch.bool)
    return SinoGraph(
        edge_index=edge_index.long().to(dev),
        edge_weight=edge_weight.float().to(dev),
        edge_flip=edge_flip.bool().to(dev),
        num_views=V, num_planes=P, mode=label,
        flip_shift=int(flip_shift) if mode != "plane" else 0,
    )
 
 
def _scan_geometry(scan: Scanner, axial_sigma):
    ld = scan.lor_desc
    V, P = int(ld.num_views), int(ld.num_planes)
    start = torch.as_tensor(ld.start_plane_index).cpu().long()
    end = torch.as_tensor(ld.end_plane_index).cpu().long()
    z = torch.as_tensor(scan.scanner.ring_positions).cpu().double()
    zc = 0.5 * (z[start] + z[end])                           # axial centre of each plane (mm)
    sigma = axial_sigma if axial_sigma is not None else float(z.sort().values.diff().median())
    angles = torch.arange(V, dtype=torch.float64) * math.pi / V   # uniform views over [0, pi)
    return V, P, start, end, zc, sigma, angles
 
 
def _check_args(mode, axial):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if axial not in AXIAL:
        raise ValueError(f"axial must be one of {AXIAL}, got {axial!r}")
 
 
def _label(mode, axial):
    return mode if mode == "local" else f"{mode}/{axial}"
 
 
# --------------------------------------------------------------------------- #
# Single-level graph (GLMNetwork)
# --------------------------------------------------------------------------- #
def build_graph(scan: Scanner, mode: str = "local", axial: str = "shift",
                axial_sigma: float = None, flip_shift: int = None) -> SinoGraph:
    """mode: "local" | "axial" | "plane";  axial: "shift" | "interleave" | "both"
    axial_sigma: width (mm) of the axial weight; None = one ring pitch,
                 math.inf = all axial weights 1.
    flip_shift:  radial shift for wrap edges; None = measure it from the
                 scanner's LOR geometry (wrap_shift). Unused in "plane" mode."""
    _check_args(mode, axial)
    V, P, start, end, zc, sigma, angles = _scan_geometry(scan, axial_sigma)
 
    q = _swapped_planes(start, end) if mode != "plane" else torch.arange(P)
    axial_edges = (_ring_pair_axial(start, end, zc, axial, sigma)
                   if mode in ("axial", "plane") else None)
    if mode != "plane" and flip_shift is None:
        flip_shift = wrap_shift(scan)
    return _make_graph(angles, q, axial_edges, mode, flip_shift or 0,
                       scan.scanner.dev, _label(mode, axial))


# --------------------------------------------------------------------------- #
# Learned graph (GLMNetwork with LearnedEdgeWeights)
# --------------------------------------------------------------------------- #
def _plane_class(da: int, db: int):
    """One representative of (da, db) under the scanner symmetries: reversed edge / axial
    flip (-da, -db) and ring swap (db, da)."""
    return max((da, db), (-da, -db), (db, da), (-db, -da))


def build_learned_graph(scan: Scanner, angular_range: int = 8, plane_pairs=None,
                        diag_views: int = 0, flip_shift: int = None, diag_pairs=None,
                        long_range=(), long_range_kinds=("K", "plain")) -> SinoGraph:
    """Candidate graph for learned edge weights (see the module docstring).

    angular_range: same plane, views 1..angular_range apart. Past the last view an edge wraps
                   to the ring-swapped plane with edge_flip=True, as the "local" wrap edge.
    plane_pairs:   (P, P) bool, candidate plane pairs (symmetric, no diagonal), e.g. from
                   utils.plane_coupling.plane_candidates; None = no plane edges.
    diag_views:    also connect plane pairs at views 1..diag_views apart.
    diag_pairs:    optional list of diag_views (P, P) bool masks, one per view offset k:
                   [p, q] = connect (view v, plane p) to (view v + k, plane q), e.g. from
                   utils.plane_coupling.diag_candidates; None = use plane_pairs at every k.
    long_range:    list of (k, (K_fwd, K_bwd)) for long-range angular edges, views k apart in
                   the same plane (angular_range < k <= V/2); K_fwd / K_bwd (R, R) map a message
                   from view v to v + k / from v + k to v (utils.plane_coupling.window_matrices).
    long_range_kinds: "K" adds them as K-mapped edges ("view_K", k), "plain" as bin-to-bin
                   edges ("view_far", k); both = the two versions compete in one graph.
    All edge weights are 1; the learned weight of each edge's type multiplies them."""
    V, P, start, end, zc, _, _ = _scan_geometry(scan, None)
    q = _swapped_planes(start, end)
    if flip_shift is None:
        flip_shift = wrap_shift(scan)
    if diag_pairs is not None:
        diag_views = len(diag_pairs)
    elif diag_views and plane_pairs is not None:
        diag_pairs = [plane_pairs] * diag_views
    if 2 * max(angular_range, diag_views) >= V:
        raise ValueError(f"angular range {max(angular_range, diag_views)} too large for {V} views")

    src, dst, flip, etype, kmap = [], [], [], [], []
    keys, lookup = [], {}
    kmats = []

    def type_id(key) -> int:
        if key not in lookup:
            lookup[key] = len(keys)
            keys.append(key)
        return lookup[key]

    def add(a, b, f, t, km=(-1, -1)):
        """Undirected edges a <-> b (1D node-index tensors), wrap flags f (bool tensor), type ids t,
        K-matrix index of a -> b and of b -> a (-1 = bin-to-bin)."""
        t = torch.as_tensor(t, dtype=torch.long).expand(a.numel())
        src.extend([a, b]); dst.extend([b, a])
        flip.extend([f, f]); etype.extend([t, t])
        kmap.extend([torch.full((a.numel(),), km[0]), torch.full((a.numel(),), km[1])])

    def step(v, p_target, k):
        """Node at view v + k of plane p_target; past the last view: wrap to the ring-swapped plane."""
        vt = v + k
        wrap = vt >= V
        pt = torch.where(wrap, q[p_target], p_target)
        return torch.where(wrap, vt - V, vt) * P + pt, wrap

    v = torch.arange(V)[:, None].expand(V, P).ravel()
    p = torch.arange(P)[None, :].expand(V, P).ravel()

    # ---- angular edges: same plane, views k apart -----------------------------
    for k in range(1, angular_range + 1):
        b, wrap = step(v, p, k)
        add(v * P + p, b, wrap, type_id(("view", k)))

    # ---- long-range angular edges: same plane, views k apart -----------------
    for k, mats in long_range:
        if not angular_range < k <= V // 2:
            raise ValueError(f"long-range offset {k} must be in {angular_range + 1}..{V // 2}")
        sel = v < V - k if 2 * k == V else torch.ones_like(v, dtype=torch.bool)   # half a turn: once
        b, wrap = step(v[sel], p[sel], k)
        a = v[sel] * P + p[sel]
        if "K" in long_range_kinds:
            m = len(kmats)
            kmats.extend([torch.as_tensor(mats[0], dtype=torch.float32),
                          torch.as_tensor(mats[1], dtype=torch.float32)])
            add(a, b, wrap, type_id(("view_K", k)), km=(m, m + 1))    # a -> b: forward, b -> a: backward
        if "plain" in long_range_kinds:
            add(a, b, wrap, type_id(("view_far", k)))

    vv = torch.arange(V)
    if plane_pairs is not None:
        pairs = torch.as_tensor(plane_pairs, dtype=torch.bool).cpu()
        if not bool((pairs == pairs.T).all()) or bool(pairs.diagonal().any()):
            raise ValueError("plane_pairs must be symmetric with an empty diagonal")

        # ---- plane edges: same view, candidate plane pairs --------------------
        for p1, p2 in torch.nonzero(torch.triu(pairs, 1)).tolist():
            key = ("plane",) + _plane_class(int(start[p2] - start[p1]), int(end[p2] - end[p1]))
            add(vv * P + p1, vv * P + p2, torch.zeros(V, dtype=torch.bool), type_id(key))

    # ---- diagonal edges: views k apart AND a candidate plane pair -------------
    for k, dp in enumerate(diag_pairs or [], start=1):
        dp = torch.as_tensor(dp, dtype=torch.bool).cpu()
        if bool(dp.diagonal().any()):
            raise ValueError("diag_pairs must have an empty diagonal (same plane = angular edge)")
        for p1, p2 in torch.nonzero(dp).tolist():                 # ordered: plane p1 at view v -> p2 at v + k
            b, wrap = step(vv, torch.full((V,), p2), k)
            key = ("diag", k) + _plane_class(int(start[p2] - start[p1]), int(end[p2] - end[p1]))
            add(vv * P + p1, b, wrap, type_id(key))

    edge_index = torch.stack([torch.cat(src), torch.cat(dst)]).long()
    n_pairs = 0 if plane_pairs is None else int(torch.as_tensor(plane_pairs).sum()) // 2
    return SinoGraph(
        edge_index=edge_index.to(scan.scanner.dev),
        edge_weight=torch.ones(edge_index.size(1), device=scan.scanner.dev),
        edge_flip=torch.cat(flip).bool().to(scan.scanner.dev),
        num_views=V, num_planes=P,
        mode=(f"learned(views<=±{angular_range}, {n_pairs} plane pairs, diag<=±{diag_views}"
              + (f", long-range {[k for k, _ in long_range]} {'+'.join(long_range_kinds)}" if long_range else "")
              + ")"),
        flip_shift=int(flip_shift),
        edge_type=torch.cat(etype).to(scan.scanner.dev), type_keys=keys,
        edge_kmap=torch.cat(kmap).long().to(scan.scanner.dev) if kmats else None,
        kmats=torch.stack(kmats).to(scan.scanner.dev) if kmats else None,
    )

 
# --------------------------------------------------------------------------- #
# Multi-level hierarchy (GUNet)
# --------------------------------------------------------------------------- #
@dataclass
class SinoHierarchy:
    graphs: list        # graphs[l]: SinoGraph at level l (0 = full resolution), l = 0..levels
    assign: list        # assign[l]: (N_l,) long, node at level l -> node at level l+1
    counts: list        # counts[l]: (N_{l+1},) float, number of level-l nodes in each cluster
    pool_planes: bool
 
    @property
    def levels(self) -> int:
        return len(self.assign)
 
    def summary(self) -> str:
        lines = [f"SinoHierarchy: {self.levels} pooling levels, "
                 f"{'views + planes' if self.pool_planes else 'views only'}"]
        for l, g in enumerate(self.graphs):
            lines.append(f"  L{l}: {g.summary()}")
        return "\n".join(lines)
    
    def to(self, device) -> "SinoHierarchy":
        return SinoHierarchy([g.to(device) for g in self.graphs],
                             [a.to(device) for a in self.assign],
                             [c.to(device) for c in self.counts],
                             self.pool_planes)
 
 
def _pool_views(angles: torch.Tensor):
    """Pair neighbouring views (2k, 2k+1) -> k
    e.g. views 0,1 -> 0; 2,3 -> 1; ... the last view is alone if V is odd.
    """
    vc = torch.arange(angles.numel()) // 2
    n = int(vc.max()) + 1
    angles_c = torch.zeros(n, dtype=angles.dtype).index_add_(0, vc, angles)
    angles_c /= torch.bincount(vc, minlength=n).to(angles.dtype)
    return vc, angles_c
 
 
def _pool_planes(zc: torch.Tensor, rings):
    """Michelogram-style plane pooling. rings = (start, end) at level 0, else None.
    If there are oblique planes (MRD > 0), perform michelogram-like mashing
    """
    if rings is not None and bool((rings[0] != rings[1]).any()):
        # oblique planes present, group by (a + b) - will be true for all planes sharing same center
        # e.g. with a MRD=2, (1,1) merged with (0,2) and (2,0), (1,2) merged with (2,1)
        _, pc = torch.unique(rings[0] + rings[1], sorted=True, return_inverse=True)   # same a + b
    else:
        # no oblique planes, sort by z and pair neighbors. If odd, last plane forms it's own cluster
        order = torch.argsort(zc)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(order.numel())
        pc = rank // 2                                                              # pair in z
    n = int(pc.max()) + 1
    zc_c = torch.zeros(n, dtype=zc.dtype).index_add_(0, pc, zc)
    zc_c /= torch.bincount(pc, minlength=n).to(zc.dtype)
    return pc, zc_c
 
 
def build_hierarchy(scan: Scanner, levels: int = 2, mode: str = "local", axial: str = "shift",
                    pool_planes: bool = False, axial_sigma: float = None,
                    flip_shift: int = None) -> SinoHierarchy:
    """Graphs for levels 0..levels plus the pooling assignments between them.
 
    mode / axial / axial_sigma / flip_shift: as in build_graph (applied at every
    level; with pool_planes=True, coarse axial edges join neighbouring planes in z).
    pool_planes: False = pool views only; True = pool views and planes.
    """
    _check_args(mode, axial)
    if levels < 1:
        raise ValueError("levels must be >= 1")
    dev = scan.scanner.dev
    g0 = build_graph(scan, mode, axial, axial_sigma, flip_shift)
    V, P, start, end, zc, sigma, angles = _scan_geometry(scan, axial_sigma)
 
    # get the ring-swapped parter of each plane
    q = _swapped_planes(start, end) if mode != "plane" else torch.arange(P)
    rings = (start, end)
    axial_edges = (_ring_pair_axial(start, end, zc, axial, sigma)
                   if mode in ("axial", "plane") else None)
 
    graphs, assign, counts = [g0], [], []
    for l in range(1, levels + 1):
        vc, angles = _pool_views(angles)
        if pool_planes:
            pc, zc = _pool_planes(zc, rings)
            rings = None
            q = torch.arange(zc.numel())                      # coarse planes are their own wrap partner
            axial_edges = _chain_axial(zc, sigma) if mode in ("axial", "plane") else None
        else:
            pc = torch.arange(P)
        Vc, Pc = angles.numel(), zc.numel()
        if Vc < 3:
            raise ValueError(f"level {l} would have only {Vc} views; use fewer levels")
 
        a = (vc[:, None] * Pc + pc[None, :]).ravel()          # node (v, p) -> (vc[v], pc[p])
        assign.append(a.to(dev))
        counts.append(torch.bincount(a, minlength=Vc * Pc).float().to(dev))
        graphs.append(_make_graph(angles, q, axial_edges, mode, g0.flip_shift, dev,
                                  f"{_label(mode, axial)}@L{l}"))
        P = Pc
    return SinoHierarchy(graphs, assign, counts, pool_planes)
 
 
# --------------------------------------------------------------------------- #
# Wrap-edge checks
# --------------------------------------------------------------------------- #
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