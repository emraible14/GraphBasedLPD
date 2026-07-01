from torch_geometric.nn import GCNConv, SAGEConv
import torch.nn as nn
import torch
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import add_self_loops as add_self_loops_fn, degree

# ---------------------------------------------------------------------------
# Baseline module (original "flatten" variant) -- kept unchanged for A/B.
# The detector dimension R is flattened into the GNN feature vector, so the
# graph conv learns a dense (c_out*R) x (c_out*R) transform that mixes every
# detector pixel with every other.
# ---------------------------------------------------------------------------
class GLMModule(nn.Module):
    def __init__(self, c_in, c_out, R, kernel_size, pool, k=4, include_global=False, model_type='gcn'):
        super().__init__()

        self.c_out = c_out
        self.R = R
        self.k = k

        self.f0 = nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2)
        self.relu0 = nn.ReLU()
        
        self.include_global = include_global
        self.alpha_local = nn.Parameter(torch.tensor(0.1))
        if include_global:
            self.alpha_global = nn.Parameter(torch.tensor(0.1))

        self.pool = pool
        if self.pool:
            self.proj = nn.Linear(R, k)
            G_in = c_out * k
            G_out = c_out
        else:
            G_in = c_out * R
            G_out = c_out * R

        self.model_type = model_type
        if self.model_type == 'gcn':
            self.G_local = GCNConv(G_in, G_out, add_self_loops=True, normalize=True)
            if self.include_global:
                self.G_global = GCNConv(G_in, G_out, add_self_loops=False)
        elif self.model_type == 'sage':
            self.G_local = SAGEConv(G_in, G_out, aggr='mean')
            if self.include_global:
                self.G_global = SAGEConv(G_in, G_out, aggr='mean')

        self.f1 = nn.Conv1d(c_out, c_out, kernel_size, padding=kernel_size // 2)
        self.relu1 = nn.ReLU()

    def forward(self, x, local_edge_index, global_edge_index, local_edge_weight=None, global_edge_weight=None):
        '''
            Args:
                x: torch.Tensor, VRP
                    Sinogram data with shape [N (source positions, V*P), c_in (channels), R (detector pixels)]
                edge_index: torch.Tensor
                    Graph connectivity (adjacency) representing the scanner geometry
                edge_weight: torch.Tensor
        '''
        # Plain 1D convolutional layer in detector's dimension
        x_filtered = self.f0(x)
        x_filtered = self.relu0(x_filtered)
        
        N, c_out, R = x_filtered.shape

        # flatten for GNN
        if self.pool:
            # pool features
            x_pool = self.proj(x_filtered)   # (N, C, k)
            x_flat = x_pool.reshape(N, c_out * self.k)   # (N, C_out * k)
        else:
            # flatten
            x_flat = x_filtered.reshape(N, -1)   # (N, C*R)

        # Apply GNN to aggregate from neighboring source positions
        if self.model_type == 'gcn':
            x_agg = self.alpha_local * self.G_local(x_flat, local_edge_index, local_edge_weight)
            if self.include_global:
                x_agg = x_agg + self.alpha_global * self.G_global(x_flat, global_edge_index, global_edge_weight)
        elif self.model_type == 'sage':
            x_agg = self.alpha_local * self.G_local(x_flat, local_edge_index)
            if self.include_global:
                x_agg = x_agg + self.alpha_global * self.G_global(x_flat, global_edge_index)

        # expand back out
        if self.pool:
            x_agg = x_agg.unsqueeze(-1)           # (N, C, 1)
            x_agg = x_agg.expand(-1, -1, R)      # (N, C, R)
        else:
            x_agg = x_agg.reshape(N, c_out, R)

        x_agg = x_filtered + x_agg

        # Residual 1D convolutational layer in detector's dimension
        x_refined = self.f1(x_agg)
        x_out = self.relu1(x_refined + x_agg)

        return x_out


# ---------------------------------------------------------------------------
# Per-pixel graph aggregation.
# Treats the detector dimension R as a batch axis: message passing aggregates
# over graph neighbours (the N / source-position axis) INDEPENDENTLY for every
# detector pixel. Channels may be mixed by a shared 1x1 transform (same weights
# for every detector pixel), but detector pixels are never mixed together.
# This matches the paper's decorrelation of "filter along detector (CNN)" vs
# "aggregate across views (graph)" and avoids the (c_out*R)^2 parameter blow-up.
# ---------------------------------------------------------------------------
class PerPixelGraphConv(nn.Module):
    """
    Args:
        channels: number of feature channels C (graph operates on (N, C, R)).
        normalization: 'sym'  -> symmetric GCN norm  D^-1/2 (A+I) D^-1/2  (gcn)
                       'mean' -> mean over neighbours                     (sage)
        add_self_loops: whether to include the node's own feature.
        channel_mix: if True, apply a shared 1x1 conv (C->C) before aggregation
                     (mixes channels only, never detector pixels). If False, the
                     graph step is a pure parameter-free neighbourhood average,
                     closest to eq. (18)'s aggregation.
    """

    def __init__(self, channels, normalization='sym', add_self_loops=True, channel_mix=True):
        super().__init__()
        self.normalization = normalization
        self.add_self_loops = add_self_loops
        self.lin = nn.Conv1d(channels, channels, kernel_size=1) if channel_mix else None

    def forward(self, x, edge_index, edge_weight=None):
        # x: (N, C, R)  -- N here is the (possibly batched) number of nodes
        N = x.size(0)

        if self.lin is not None:
            x = self.lin(x)  # mix channels only, shared across all detector pixels

        if self.normalization == 'sym':
            edge_index, norm = gcn_norm(
                edge_index, edge_weight, num_nodes=N,
                add_self_loops=self.add_self_loops, dtype=x.dtype,
            )
        else:  # 'mean'
            if self.add_self_loops:
                edge_index, edge_weight = add_self_loops_fn(
                    edge_index, edge_weight, fill_value=1.0, num_nodes=N
                )
            row, _ = edge_index
            deg = degree(row, num_nodes=N, dtype=x.dtype).clamp(min=1.0)
            norm = (1.0 / deg)[row]
            if edge_weight is not None:
                norm = norm * edge_weight

        row, col = edge_index

        norm = norm.to(x.dtype)
        # gather source-node features, scale by normalization, scatter-add to targets
        msg = x[col] * norm.view(-1, 1, 1)   # (E, C, R)
        out = x.new_zeros(x.shape)
        out.index_add_(0, row, msg)
        return out


class GLMModulePerPixel(nn.Module):
    """
    Per-pixel variant of GLMModule. Same constructor / forward signature so it
    can be A/B tested by swapping the class.

    Note: `pool` and `k` are accepted for interface compatibility but ignored,
    since pooling collapses the detector dimension this variant preserves.
    """

    def __init__(self, c_in, c_out, R, kernel_size, pool, k=4, include_global=False, model_type='gcn'):
        super().__init__()

        self.c_out = c_out
        self.R = R
        self.include_global = include_global
        self.model_type = model_type

        self.f0 = nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2)
        self.relu0 = nn.ReLU()

        self.alpha_local = nn.Parameter(torch.tensor(0.1))
        if include_global:
            self.alpha_global = nn.Parameter(torch.tensor(0.1))

        norm = 'sym' if model_type == 'gcn' else 'mean'
        self.G_local = PerPixelGraphConv(
            c_out, normalization=norm, add_self_loops=True, channel_mix=True
        )
        if include_global:
            self.G_global = PerPixelGraphConv(
                c_out, normalization=norm, add_self_loops=False, channel_mix=True
            )

        self.f1 = nn.Conv1d(c_out, c_out, kernel_size, padding=kernel_size // 2)
        self.relu1 = nn.ReLU()

    def forward(self, x, local_edge_index, global_edge_index, local_edge_weight=None, global_edge_weight=None):
        # x: (N, c_in, R)
        x_filtered = self.relu0(self.f0(x))   # (N, c_out, R)

        x_agg = self.alpha_local * self.G_local(x_filtered, local_edge_index, local_edge_weight)
        if self.include_global:
            x_agg = x_agg + self.alpha_global * self.G_global(
                x_filtered, global_edge_index, global_edge_weight
            )

        x_agg = x_filtered + x_agg              # residual around the graph step

        x_refined = self.f1(x_agg)
        x_out = self.relu1(x_refined + x_agg)   # residual around f1
        return x_out


def batch_graph(edge_index, edge_weight, num_nodes_per_graph, batch_size):
    """
    Replicate a single-sample graph into a disjoint union of `batch_size` copies.

    Each copy b is shifted by b * num_nodes_per_graph so the sub-graphs stay
    disconnected (block-diagonal adjacency). Works for both the flatten variant
    (PyG GCNConv) and the per-pixel variant (index_add), since both are plain
    message passing over whatever node set they are given.
    """
    if edge_index.numel() == 0 or batch_size == 1:
        return edge_index, edge_weight

    E = edge_index.size(1)
    device = edge_index.device
    offset = (torch.arange(batch_size, device=device) * num_nodes_per_graph)
    offset = offset.repeat_interleave(E)                  # (B*E,)
    bidx = edge_index.repeat(1, batch_size) + offset      # (2, B*E)
    bw = None if edge_weight is None else edge_weight.repeat(batch_size)
    return bidx, bw


class GLMNetwork(nn.Module):
    """
    Stacked GLM Network.

    variant:
        'flatten'  -> original GLMModule (detector dim flattened into GNN features)
        'perpixel' -> GLMModulePerPixel (detector dim kept as a batch axis)

    forward() accepts:
        (R, V, P)          -> single sinogram, c_in == 1          (eval path)
        (B, R, V, P)       -> batched sinograms, c_in == 1        (denoiser)
        (B, C_in, R, V, P) -> batched with channels              (LPD dual layer)
    and returns the same layout (the channel axis is kept whenever the input was
    5D or c_out > 1).

    Graph handling: pass the edge tensors either to forward(), OR once at
    construction (they are registered as buffers and move with .to(device)). The
    latter lets the module be called as layer(x) with no extra args -- required
    inside LPD, which invokes every dual/primal layer uniformly as layer(tensor).

    Batching uses a disjoint-union graph (B copies offset by b*N), so message
    passing never crosses samples; a smaller final batch is handled automatically.
    """

    def __init__(self, R, c_in=1, c_out=1, c_hidden=16, kernel_size=7, num_modules=3,
                 pool=False, k=4, include_global=False, model_type='gcn', variant='perpixel',
                 local_edge_index=None, local_edge_weight=None,
                 global_edge_index=None, global_edge_weight=None):
        super().__init__()

        self.c_out = c_out
        self.include_global = include_global

        # cache for the tiled (disjoint-union) edges, keyed by batch size.
        # reset automatically if the source graph / device changes (see _tiled_edges).
        self._edge_cache = {}
        self._edge_sig = None

        # optionally hold the graph internally so forward(x) needs only x.
        # buffers are non-persistent: geometry isn't saved in the checkpoint.
        self._has_graph = local_edge_index is not None
        if self._has_graph:
            self.register_buffer('_lei', local_edge_index, persistent=False)
            self.register_buffer('_lew', local_edge_weight, persistent=False)
            self.register_buffer('_gei', global_edge_index, persistent=False)
            self.register_buffer('_gew', global_edge_weight, persistent=False)

        if variant == 'flatten':
            Module = GLMModule
        elif variant == 'perpixel':
            Module = GLMModulePerPixel
        else:
            raise ValueError(f"unknown variant '{variant}' (use 'flatten' or 'perpixel')")

        modules = []
        for i in range(num_modules):
            cin = c_in if i == 0 else c_hidden
            cout = c_out if i == num_modules - 1 else c_hidden
            modules.append(Module(cin, cout, R, kernel_size, pool, k, include_global, model_type))

        self.glm_modules = nn.ModuleList(modules)

    def _tiled_edges(self, eil, ewl, eig, ewg, N, B):
        """
        Return the disjoint-union edges for batch size B, tiling the single-sample
        graph only when needed. Cached per B; the cache is invalidated whenever the
        source local edge tensor (identity or device) changes, so moving the model
        with .to(device) or swapping the graph resets it safely.
        """
        use_global = (self.include_global and eig is not None and eig.numel() > 0)
        sig = (eil.data_ptr(), str(eil.device), eig.data_ptr() if use_global else None)
        if self._edge_sig != sig:
            self._edge_sig = sig
            self._edge_cache = {}

        cached = self._edge_cache.get(B)
        if cached is None:
            el, ewl_t = batch_graph(eil, ewl, N, B)
            if use_global:
                eg, ewg_t = batch_graph(eig, ewg, N, B)
            else:
                eg, ewg_t = eig, ewg
            cached = (el, ewl_t, eg, ewg_t)
            self._edge_cache[B] = cached
        return cached

    def forward(self, x, edge_index_local=None, edge_index_global=None,
                edge_weight_local=None, edge_weight_global=None):

        # resolve graph: explicit args win, else fall back to stored buffers
        if edge_index_local is None and self._has_graph:
            edge_index_local = self._lei
            edge_weight_local = self._lew
            edge_index_global = self._gei
            edge_weight_global = self._gew

        ndim = x.dim()
        if ndim == 5:                                   # (B, C, R, V, P)  -- LPD
            B, C, R, V, P = x.shape
            x = x.permute(0, 3, 4, 2, 1).reshape(B * V * P, R, C).permute(0, 2, 1)
        elif ndim == 4:                                 # (B, R, V, P)
            B, R, V, P = x.shape
            x = x.permute(0, 2, 3, 1).reshape(B * V * P, R).unsqueeze(1)
        elif ndim == 3:                                 # (R, V, P)
            B = 1
            R, V, P = x.shape
            x = x.permute(1, 2, 0).reshape(V * P, R).unsqueeze(1)
        else:
            raise ValueError(
                f"expected (R,V,P), (B,R,V,P) or (B,C,R,V,P), got {tuple(x.shape)}"
            )

        N = V * P
        el, ewl, eg, ewg = self._tiled_edges(
            edge_index_local, edge_weight_local,
            edge_index_global, edge_weight_global, N, B,
        )

        for module in self.glm_modules:
            x = module(x, el, eg, ewl, ewg)

        if ndim == 5:
            x = x.reshape(B, V, P, self.c_out, R).permute(0, 3, 4, 1, 2)   # (B, c_out, R, V, P)
        elif ndim == 4:
            x = x.reshape(B, V, P, self.c_out, R).permute(0, 3, 4, 1, 2)   # (B, c_out, R, V, P)
            if self.c_out == 1:
                x = x.squeeze(1)                                           # (B, R, V, P)
        else:
            x = x.reshape(V, P, self.c_out, R).permute(2, 3, 0, 1)         # (c_out, R, V, P)
            if self.c_out == 1:
                x = x.squeeze(0)                                           # (R, V, P)
        return x