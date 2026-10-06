import torch.nn as nn
import torch
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm
 
def _shift_bins(x: torch.Tensor, k: int) -> torch.Tensor:
    """out[..., r] = x[..., r + k] along the last (radial) axis, zero-filled at the edge."""
    if k > 0:
        return F.pad(x[..., k:], (0, k))
    if k < 0:
        return F.pad(x[..., :k], (-k, 0))
    return x
 
 
# --------------------------------------------------------------------------- #
# Message passing (the ⊕ in eq. 18) -- PyG MessagePassing + gcn_norm
# --------------------------------------------------------------------------- #
class GraphAggregate(MessagePassing):
    """Parameter-free GCN propagation, D^-1/2 (A + I) D^-1/2 (eq. 14),
    over the node axis of x (B, N, C, R).
 
    No weight matrix Theta: channel mixing lives in f0/f1.
    Self-loops are appended here (not inside gcn_norm) so edge_flip stays
    aligned with the edge list.
    On wrap edges (edge_flip=True) the source row is mirrored along R and then
    shifted by flip_shift bins, because s = 0 need not sit at the array centre.
    flip_shift comes with the graph (SinoGraph.flip_shift), not the model.
    cached=True stores the normalised graph after the first call -- only use
    it when the geometry is fixed for the whole run.
    """
 
    def __init__(self, add_self_loops: bool = True, cached: bool = False):
        super().__init__(aggr="add", node_dim=1)
        self.add_self_loops = add_self_loops
        self.cached = cached
        self._cache = None
        self._flip_shift = 0
 
    def _normalise(self, edge_index, edge_weight, edge_flip, num_nodes, dtype):
        dev = edge_index.device
        E = edge_index.size(1)
        w = (torch.ones(E, device=dev, dtype=dtype) if edge_weight is None
             else edge_weight.to(device=dev, dtype=dtype))
        flip = (torch.zeros(E, dtype=torch.bool, device=dev) if edge_flip is None
                else edge_flip.to(dev))
        if self.add_self_loops:
            loop = torch.arange(num_nodes, device=dev)
            edge_index = torch.cat([edge_index, torch.stack([loop, loop])], dim=1)
            w = torch.cat([w, torch.ones(num_nodes, device=dev, dtype=dtype)])
            flip = torch.cat([flip, torch.zeros(num_nodes, dtype=torch.bool, device=dev)])
        edge_index, w = gcn_norm(edge_index, w, num_nodes=num_nodes,
                                 add_self_loops=False, flow=self.flow, dtype=dtype)
        return edge_index, w, flip
 
    def forward(self, x, edge_index, edge_weight=None, edge_flip=None, flip_shift=0):
        self._flip_shift = int(flip_shift)
        if self.cached and self._cache is not None:
            edge_index, w, flip = self._cache
        else:
            edge_index, w, flip = self._normalise(edge_index, edge_weight, edge_flip,
                                                  x.size(1), x.dtype)
            if self.cached:
                self._cache = (edge_index, w, flip)
        return self.propagate(edge_index, x=x, edge_weight=w, edge_flip=flip)
 
    # def message(self, x_j, edge_weight, edge_flip):
    #     # x_j: (B, E, C, R) -- source rows; reverse R on wrap edges (s -> -s)
    #     if bool(edge_flip.any()):
    #         idx = edge_flip.nonzero().squeeze(1)
    #         wrapped = _shift_bins(x_j.index_select(1, idx).flip(-1), self._flip_shift)
    #         x_j = x_j.index_copy(1, idx, wrapped)
    #     return x_j * edge_weight.view(1, -1, 1, 1)
    # def message(self, x_j, edge_weight, edge_flip):
    #     # x_j: (B, E, C, R) -- source rows; reverse R on wrap edges (s -> -s)
    #     if bool(edge_flip.any()):
    #         wrapped = _shift_bins(x_j.flip(-1), self._flip_shift)
    #         x_j = torch.where(edge_flip.view(1, -1, 1, 1), wrapped, x_j)
    #     return x_j * edge_weight.view(1, -1, 1, 1)
    def message(self, x_j, edge_weight, edge_flip):
        # x_j: (B, E, C, R). Wrap edges take the radially flipped and shifted profile.
        if bool(edge_flip.any()):
            idx = edge_flip.nonzero().squeeze(1)                       # (E_wrap,)
            wrapped = _shift_bins(x_j.index_select(1, idx).flip(-1), self._flip_shift)
            # Gather map: wrap edge e reads from row E + k of [x_j | wrapped];
            # every other edge reads its own row.
            E = x_j.size(1)
            src = torch.arange(E, device=x_j.device)
            src[idx] = E + torch.arange(idx.numel(), device=x_j.device)
            x_j = torch.cat([x_j, wrapped], dim=1).index_select(1, src)
        return x_j * edge_weight.view(1, -1, 1, 1)
 
    def reset_cache(self):
        self._cache = None
 
class GLMModule(nn.Module):
    """One GLM module: f0 (Conv1d+ReLU) -> ⊕ (graph) -> f1 (residual Conv1d+ReLU)."""
 
    def __init__(self, c_in, c_out, kernel_size, add_self_loops=True, cached=False):
        super().__init__()
 
 
        self.f0 = nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2)
        self.relu0 = nn.ReLU()
        
        self.agg = GraphAggregate(add_self_loops, cached)
 
        self.f1 = nn.Conv1d(c_out, c_out, kernel_size, padding=kernel_size // 2)
        self.relu1 = nn.ReLU()
 
    def forward(self, x, edge_index, edge_weight=None, edge_flip=None, flip_shift=0):
        '''
            Args:
                x: torch.Tensor
                    Sinogram data with shape [B (batchs), N (source positions, V*P), C (channels), R (detector pixels)]
                edge_index: torch.Tensor
                    Graph connectivity (adjacency) representing the scanner geometry
                edge_weight: torch.Tensor
                edge_flip: torch.Tensor (E,) bool
                    True on wrap edges (last view -> first view of the ring-swapped plane)
                flip_shift: int
                    radial shift applied after the flip on wrap edges
        '''
 
        B, N, C, R = x.shape
 
        # Plain 1D convolutional layer in detector's dimension
        x_filtered = self.f0(x.reshape(B * N, C, R))
        x_filtered = self.relu0(x_filtered).reshape(B, N, -1, R)
        
        # Message passing step, aggregate from neighbors
        x_agg = self.agg(x_filtered, edge_index, edge_weight, edge_flip, flip_shift).reshape(B * N, -1, R)
 
        # Residual 1D convolutational layer in detector's dimension
        x_refined = self.f1(x_agg)
        x_out = self.relu1(x_refined + x_agg).reshape(B, N, -1, R)
 
        return x_out
 
 
class GLMNetwork(nn.Module):
    """Stack of GLM modules on (B, C, R, V, P) sinograms.
 
    linear_head=False (original): the last module maps to c_out and ends in ReLU,
        so the output is non-negative (sinogram denoising).
    linear_head=True: every module has c_hidden channels and a 1x1 Conv1d head maps
        to c_out with no activation (unless final_activation is given). Use this
        inside LPD, where the dual network outputs signed updates h <- h + net(.).
    """
 
    def __init__(self, c_in=1, c_out=1, c_hidden=16, kernel_size=7, num_modules=3,
                 linear_head=False, final_activation=None, add_self_loops=True, cached=False):
        super().__init__()
 
        modules = []
        for i in range(num_modules):
            last = i == num_modules - 1
            modules.append(GLMModule(c_in if i == 0 else c_hidden,
                                     c_out if (last and not linear_head) else c_hidden,
                                     kernel_size,
                                     add_self_loops,
                                     cached))
        self.glm_modules = nn.ModuleList(modules)
        self.head = nn.Conv1d(c_hidden, c_out, kernel_size=1) if linear_head else None
        self.final_activation = final_activation() if final_activation is not None else None
 
    def forward(self, x, edge_index, edge_weight=None, edge_flip=None, flip_shift=0):
        B, C, R, V, P = x.shape
        x = x.permute(0, 3, 4, 1, 2).reshape(B, V * P, C, R)
 
        for module in self.glm_modules:
            x = module(x, edge_index, edge_weight, edge_flip, flip_shift)
 
        if self.head is not None:
            x = self.head(x.reshape(B * V * P, -1, R)).reshape(B, V * P, -1, R)
        if self.final_activation is not None:
            x = self.final_activation(x)
 
        return x.reshape(B, V, P, -1, R).permute(0, 3, 4, 1, 2)