"""
Checks for the learned-graph GLM (run from the repository root, CPU is fine):

    python tests/test_learned_graph.py          # CPU
    python tests/test_learned_graph.py --cuda   # GPU (on MAIA)

1. Learned edge weights reproduce the hand-set graph: build_learned_graph with views +-1 and
   shift plane pairs, weights frozen at cos(dphi) and the Gaussian, gives the same aggregation
   as build_graph(scan, "axial", "shift") through the existing GraphAggregate path.
2. With gradients on (the _SpmmValueGrad path), outputs and gradients w.r.t. the learned
   weights and the input match autograd through PyG propagate (use_sparse=False).
3. The SmallPET candidate graphs (loose / geometric) and the MiniPETSlab grid build, are
   symmetric, have no duplicate edges, and run forward + backward through GLMNetwork.
4. K-mapped long-range edges: with K = identity they equal bin-to-bin edges; with the real
   window matrices one node's output matches a hand computation; gradients match propagate.
5. The full 3d_glm_learn_all graph (MiniPETSlab: grid + 45/90 degree edges, K-mapped and
   bin-to-bin) builds and runs forward + backward.
"""
import math
import os
import sys

import torch

sys.path.append(os.getcwd())

from models.glm import GLMNetwork, GraphAggregate, LearnedEdgeWeights
from utils.plane_coupling import diag_candidates, plane_candidates, window_matrices
from utils.scanners import MiniPETSlabScanner, SmallPETScanner
from utils.sino_graph import _scan_geometry, build_graph, build_learned_graph

torch.manual_seed(0)
dev = torch.device("cuda" if "--cuda" in sys.argv else "cpu")   # --cuda: also test the GPU sparse kernels
print(f"Testing on {dev}")


def type_weights_for_shift_graph(scan, graph):
    """Hand-set weights of the local + shift graph, per learned edge type."""
    V, P, start, end, zc, sigma, angles = _scan_geometry(scan, None)
    w = []
    for key in graph.type_keys:
        if key == ("view", 1):
            w.append(math.cos(math.pi / V))
        elif key == ("plane", 1, 1):
            p1, p2 = torch.nonzero(shift_pairs(scan))[0].tolist()     # any shift pair: same dz
            dz = float(zc[p2] - zc[p1])
            w.append(math.exp(-0.5 * (dz / sigma) ** 2))
        else:
            raise AssertionError(f"unexpected edge type {key}")
    return torch.tensor(w)


def shift_pairs(scan):
    V, P, start, end, zc, sigma, angles = _scan_geometry(scan, None)
    ds = start[None, :] - start[:, None]
    de = end[None, :] - end[:, None]
    m = (ds == de) & (ds.abs() == 1)
    return m


def check_graph(g):
    src, dst = g.edge_index
    N = g.num_nodes
    t = g.edge_type.tolist()
    e3 = set(zip(src.tolist(), dst.tolist(), t))       # K-mapped and plain long-range edges
    assert len(e3) == src.numel(), "duplicate edges"   # may join the same nodes: unique per type
    e = {(a, b) for a, b, _ in e3}
    assert all((d, s) in e for s, d in e), "graph is not symmetric"
    assert int((src == dst).sum()) == 0, "self edges"
    assert g.edge_type.numel() == src.numel() and int(g.edge_type.max()) < len(g.type_keys)
    assert int(src.max()) < N and int(dst.max()) < N


# --------------------------------------------------------------------------- #
print("1. learned weights frozen at the hand-set values == build_graph(axial, shift)")
scan = SmallPETScanner(dev)
R, V, P = scan.proj.out_shape
fixed = build_graph(scan, "axial", "shift")
learned = build_learned_graph(scan, angular_range=1, plane_pairs=shift_pairs(scan))
check_graph(learned)
assert learned.edge_index.size(1) == fixed.edge_index.size(1), \
    f"edge counts differ: {learned.edge_index.size(1)} vs {fixed.edge_index.size(1)}"
g = type_weights_for_shift_graph(scan, learned).to(dev)

x = torch.randn(2, V * P, 4, R, device=dev)
ref = GraphAggregate(use_sparse=True)(x, **fixed.as_kwargs())
out = GraphAggregate()(x, learned.edge_index, learned.edge_weight, learned.edge_flip,
                       learned.flip_shift, learned.edge_type, g)
err = float((out - ref).abs().max() / ref.abs().max())
print(f"   max relative difference {err:.2e}")
assert err < 1e-5, "learned path does not reproduce the hand-set graph"

# --------------------------------------------------------------------------- #
print("2. gradients w.r.t. the learned weights")
g1 = g.clone().requires_grad_(True)
g2 = g.clone().requires_grad_(True)
xg1 = x.clone().requires_grad_(True)
xg2 = x.clone().requires_grad_(True)
target = torch.randn_like(ref)
w_edges = learned.edge_weight * g1[learned.edge_type]      # reference: weights through gcn_norm (autograd)
ref = GraphAggregate(use_sparse=False)(xg1, learned.edge_index, w_edges, learned.edge_flip, learned.flip_shift)
(ref * target).sum().backward()
out = GraphAggregate()(xg2, learned.edge_index, learned.edge_weight, learned.edge_flip,
                       learned.flip_shift, learned.edge_type, g2)
eo = float((out - ref).abs().max() / ref.abs().max())
print(f"   forward relative difference {eo:.2e}")
assert eo < 1e-5, "learned (gradient) path forward differs"
(out * target).sum().backward()
eg = float((g1.grad - g2.grad).abs().max() / g1.grad.abs().max())
ex = float((xg1.grad - xg2.grad).abs().max() / xg1.grad.abs().max())
print(f"   d/dweights relative difference {eg:.2e}, d/dx relative difference {ex:.2e}")
assert eg < 1e-4 and ex < 1e-5, "gradients differ"

# --------------------------------------------------------------------------- #
print("3. candidate graphs build and train")
for name, sc, kind, dz, diag in [("SmallPET loose", scan, "loose", 4.0, 0),
                                 ("SmallPET geometric", scan, "geometric", 4.0, 0),
                                 ("SmallPET loose + diag", scan, "loose", 4.0, 2),
                                 ("SmallPET geometric + diag", scan, "geometric", 4.0, 2),
                                 ("MiniPETSlab grid", MiniPETSlabScanner(dev, num_rings=8), "grid", 3.0, 2)]:
    pairs, info = plane_candidates(sc, kind, max_dz_pitch=dz)
    diag_pairs = None
    if diag:
        diag_pairs, dinfo = diag_candidates(sc, kind, diag, max_dz_pitch=dz)
        info += "; " + dinfo
    lg = build_learned_graph(sc, 8, pairs, diag_pairs=diag_pairs)
    check_graph(lg)
    Rr, Vv, Pp = sc.proj.out_shape
    w0 = 3.0 * lg.num_nodes / lg.edge_index.size(1)
    net = GLMNetwork(c_in=1, c_out=1, c_hidden=8, kernel_size=7, num_modules=2, linear_head=True,
                     edge_weights=LearnedEdgeWeights(lg.type_keys, w0)).to(dev)
    xs = torch.randn(1, 1, Rr, Vv, Pp, device=dev)
    y = net(xs, **lg.as_kwargs())
    (y.square().mean() + 1e-3 * net.edge_weights.penalty()).backward()
    gw = net.edge_weights.log_w.grad
    assert y.shape == xs.shape and torch.isfinite(gw).all() and gw.abs().sum() > 0
    print(f"   {name}: {info}; {lg.edge_index.size(1)} edges, {len(lg.type_keys)} types, "
          f"init weight {w0:.4f}; forward/backward OK")

# --------------------------------------------------------------------------- #
print("4. K-mapped long-range edges")
k = 10
I = torch.eye(R)
gK = build_learned_graph(scan, 1, None, long_range=[(k, (I, I))], long_range_kinds=("K",))
gP = build_learned_graph(scan, 1, None, long_range=[(k, None)], long_range_kinds=("plain",))
check_graph(gK)
w = torch.tensor([0.7, 0.3], device=dev)
x = torch.randn(2, V * P, 4, R, device=dev)
oK = GraphAggregate()(x, gK.edge_index.to(dev), gK.edge_weight.to(dev), gK.edge_flip.to(dev), gK.flip_shift,
                      gK.edge_type.to(dev), w, gK.edge_kmap.to(dev), gK.kmats.to(dev))
oP = GraphAggregate()(x, gP.edge_index.to(dev), gP.edge_weight.to(dev), gP.edge_flip.to(dev), gP.flip_shift,
                      gP.edge_type.to(dev), w)
e = float((oK - oP).abs().max() / oP.abs().max())
print(f"   K = identity vs bin-to-bin: max relative difference {e:.2e}")
assert e < 1e-5

Kf, Kb = window_matrices(scan, k)
Kf, Kb = torch.as_tensor(Kf, device=dev), torch.as_tensor(Kb, device=dev)
gK = build_learned_graph(scan, 1, None, long_range=[(k, (Kf, Kb))], long_range_kinds=("K",)).to(dev)
out = GraphAggregate()(x, **{kk: v for kk, v in gK.as_kwargs().items() if kk != "edge_type"},
                       edge_type=gK.edge_type, type_weight=w)
# every node has 2 view-1 and 2 long-range edges, so D = 1 + 2 w1 + 2 wK everywhere
d = 1 + 2 * w[0] + 2 * w[1]
v0, p0 = 30, P // 2                                     # k <= v0 < V - k: no wrap edges involved
node = lambda vv: vv * P + p0
ref = (x[:, node(v0)] + w[0] * (x[:, node(v0 - 1)] + x[:, node(v0 + 1)])
       + w[1] * (x[:, node(v0 - k)] @ Kf.T + x[:, node(v0 + k)] @ Kb.T)) / d
e = float((out[:, node(v0)] - ref).abs().max() / ref.abs().max())
print(f"   real window matrices, one node vs hand computation: max relative difference {e:.2e}")
assert e < 1e-5

wg1, wg2 = w.clone().requires_grad_(True), w.clone().requires_grad_(True)
xg1, xg2 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
kw = {kk: v for kk, v in gK.as_kwargs().items() if kk != "edge_type"}
r1 = GraphAggregate(use_sparse=False)(xg1, **kw, edge_type=gK.edge_type, type_weight=wg1)
r2 = GraphAggregate()(xg2, **kw, edge_type=gK.edge_type, type_weight=wg2)
tgt = torch.randn_like(r1)
(r1 * tgt).sum().backward(); (r2 * tgt).sum().backward()
eo = float((r1 - r2).abs().max() / r1.abs().max())
eg = float((wg1.grad - wg2.grad).abs().max() / wg1.grad.abs().max())
ex = float((xg1.grad - xg2.grad).abs().max() / xg1.grad.abs().max())
print(f"   sparse vs propagate: forward {eo:.2e}, d/dweights {eg:.2e}, d/dx {ex:.2e}")
assert eo < 1e-5 and eg < 1e-4 and ex < 1e-5

# --------------------------------------------------------------------------- #
print("5. 3d_glm_learn_all graph (MiniPETSlab)")
sc = MiniPETSlabScanner(dev, num_rings=8)
Rr, Vv, Pp = sc.proj.out_shape
pairs, _ = plane_candidates(sc, "grid", max_dz_pitch=3.0)
diag_pairs, _ = diag_candidates(sc, "grid", 2, max_dz_pitch=3.0)
ks = sorted({int(round(dg / 180 * Vv)) for dg in (45, 90)})
lg = build_learned_graph(sc, 8, pairs, diag_pairs=diag_pairs,
                         long_range=[(kk, window_matrices(sc, kk)) for kk in ks])
check_graph(lg)
n_half = int(((lg.edge_type == lg.type_keys.index(("view_K", Vv // 2))).sum())) if 2 * ks[-1] == Vv else None
w0 = 3.0 * lg.num_nodes / lg.edge_index.size(1)
net = GLMNetwork(c_in=1, c_out=1, c_hidden=8, kernel_size=7, num_modules=2, linear_head=True,
                 edge_weights=LearnedEdgeWeights(lg.type_keys, w0)).to(dev)
lg = lg.to(dev)
xs = torch.randn(1, 1, Rr, Vv, Pp, device=dev)
y = net(xs, **lg.as_kwargs())
(y.square().mean() + 1e-3 * net.edge_weights.penalty()).backward()
gw = net.edge_weights.log_w.grad
assert y.shape == xs.shape and torch.isfinite(gw).all()
assert all(gw[lg.type_keys.index(key)].abs() > 0 for key in lg.type_keys if key[0] in ("view_K", "view_far"))
print(f"   offsets {ks} views ({', '.join(f'{180 * kk / Vv:.1f} deg' for kk in ks)}); {lg.edge_index.size(1)} edges, "
      f"{len(lg.type_keys)} types: {[key for key in lg.type_keys if key[0] in ('view_K', 'view_far')]}"
      + (f"; 90 deg K edges {n_half} (= {Pp * (Vv - Vv // 2) * 2} expected)" if n_half is not None else "")
      + "; forward/backward OK")
if n_half is not None:
    assert n_half == Pp * (Vv - Vv // 2) * 2

print("\nAll checks passed.")