import torch
from models.glm import GraphAggregate, _shift_bins
from utils.scanners import SmallPETScanner
from utils.sino_graph_2 import build_graph


class OldAggregate(GraphAggregate):
    """The previous torch.where version, as reference."""
    def forward(self, x, edge_index, edge_weight=None, edge_flip=None, flip_shift=0):
        self._fs = int(flip_shift)
        ei, w, flip = self._normalise(edge_index, edge_weight, edge_flip, x.size(1), x.dtype)
        return self.propagate(ei, x=x, edge_weight=w, edge_flip=flip)

    def message(self, x_j, edge_weight, edge_flip):
        wrapped = _shift_bins(x_j.flip(-1), self._fs)
        x_j = torch.where(edge_flip.view(1, -1, 1, 1), wrapped, x_j)
        return x_j * edge_weight.view(1, -1, 1, 1)


scan = SmallPETScanner(torch.device("cpu"), max_ring_difference=2)
for mode, axial in [("local", "shift"), ("axial", "shift"), ("plane", "shift")]:
    g = build_graph(scan, mode=mode, axial=axial)
    x = torch.randn(2, g.num_nodes, 4, 33, dtype=torch.float64, requires_grad=True)
    y_new = GraphAggregate()(x, **g.as_kwargs())
    y_old = OldAggregate()(x, **g.as_kwargs())
    g_new, = torch.autograd.grad(y_new.pow(2).sum(), x)
    g_old, = torch.autograd.grad(y_old.pow(2).sum(), x)
    print(f"{mode:6s} out diff {(y_new - y_old).abs().max().item():.1e}  "
          f"grad diff {(g_new - g_old).abs().max().item():.1e}")      # both ~1e-15

    y_sp = GraphAggregate(use_sparse=True)(x, **g.as_kwargs())
    g_sp, = torch.autograd.grad(y_sp.pow(2).sum(), x)
    print(f"       sparse out diff {(y_sp - y_old).abs().max().item():.1e}  "
          f"grad diff {(g_sp - g_old).abs().max().item():.1e}")