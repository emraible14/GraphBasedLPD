from torch_geometric.nn import GCNConv, SAGEConv
import torch.nn as nn
import torch
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import add_self_loops as add_self_loops_fn, degree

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

# ---------------------------------------------------------------------------
# Graph U-Net (view-axis coarsening)
# ---------------------------------------------------------------------------
def _batched_pool_idx(pool_index, B, N_coarse):
    """Offset a single-sample fine->coarse map into the disjoint-union batch."""
    if B == 1:
        return pool_index
    device = pool_index.device
    offs = (torch.arange(B, device=device) * N_coarse).repeat_interleave(pool_index.numel())
    return pool_index.repeat(B) + offs


def graph_pool(x, pool_index, pool_count, N_coarse, B):
    """
    Mean-pool fine nodes into coarse nodes.
        x: (B*N_fine, C, R) -> (B*N_coarse, C, R)
    """
    idx = _batched_pool_idx(pool_index, B, N_coarse)
    C, R = x.shape[1], x.shape[2]
    out = x.new_zeros(B * N_coarse, C, R)
    out.index_add_(0, idx, x)
    counts = pool_count if B == 1 else pool_count.repeat(B)
    return out / counts.view(-1, 1, 1).to(out.dtype)


def graph_unpool(x_coarse, pool_index, N_coarse, B):
    """
    Copy each coarse node's features back to its fine children (nearest unpool).
        x_coarse: (B*N_coarse, C, R) -> (B*N_fine, C, R)
    """
    idx = _batched_pool_idx(pool_index, B, N_coarse)
    return x_coarse[idx]


class GLMUNet(nn.Module):
    """
    GLM U-Net with view-axis (ring-halving) coarsening.

    Encoder: GLM block at each resolution, then mean-pool the view ring by 2.
    Bottleneck: GLM block at the coarsest resolution.
    Decoder: nearest-unpool, concat the encoder skip, GLM block.
    Each level uses its own precomputed ring graph (from GraphBuilder.build_view_hierarchy),
    so the angular receptive field grows ~2x per level. Planes and the detector
    dimension R are left intact, so skips line up trivially.

    Built on the existing GLMModulePerPixel / PerPixelGraphConv, and accepts the
    same (R,V,P) or (B,R,V,P) input as GLMNetwork. forward() takes only x; the
    geometry is registered as buffers and moves with .to(device).

    Args:
        hierarchy: ViewHierarchy from GraphBuilder.build_view_hierarchy(num_levels)
        R: detector dimension
        c_in / c_out: input / output channels (1/1 for the denoiser)
        c_base: channel width at the finest level; doubles each level down
    """

    def __init__(self, hierarchy, R, c_in=1, c_out=1, c_base=16, kernel_size=7,
                 model_type='gcn'):
        super().__init__()
        self.depth = hierarchy.num_levels
        self.c_out = c_out
        self.num_nodes = list(hierarchy.num_nodes)

        # register geometry as buffers (move with .to(device), not trained)
        self._ei, self._ew, self._pi, self._pc = [], [], [], []
        for l, (ei, ew) in enumerate(zip(hierarchy.edge_index, hierarchy.edge_weight)):
            self.register_buffer(f'ei_{l}', ei); self._ei.append(f'ei_{l}')
            self.register_buffer(f'ew_{l}', ew); self._ew.append(f'ew_{l}')
        for l, (pi, pc) in enumerate(zip(hierarchy.pool_index, hierarchy.pool_count)):
            self.register_buffer(f'pi_{l}', pi); self._pi.append(f'pi_{l}')
            self.register_buffer(f'pc_{l}', pc); self._pc.append(f'pc_{l}')

        # channel plan: enc_ch[l] at level l, bottleneck doubles once more
        enc_ch = [c_base * (2 ** l) for l in range(self.depth)]
        bott_ch = c_base * (2 ** self.depth)

        Block = GLMModulePerPixel

        # encoder: c_in -> enc_ch[0] -> ... -> enc_ch[depth-1]
        self.enc = nn.ModuleList()
        prev = c_in
        for l in range(self.depth):
            self.enc.append(Block(prev, enc_ch[l], R, kernel_size, pool=False,
                                  include_global=False, model_type=model_type))
            prev = enc_ch[l]

        # bottleneck: prev -> bott_ch
        self.bottleneck = Block(prev, bott_ch, R, kernel_size, pool=False,
                                include_global=False, model_type=model_type)

        # decoder: (unpooled + skip) -> enc_ch[l], walking levels depth-1 .. 0
        self.dec = nn.ModuleList()
        prev = bott_ch
        for l in reversed(range(self.depth)):
            self.dec.append(Block(prev + enc_ch[l], enc_ch[l], R, kernel_size, pool=False,
                                  include_global=False, model_type=model_type))
            prev = enc_ch[l]

        # head: enc_ch[0] -> c_out (plain detector-axis conv, no activation)
        self.head = nn.Conv1d(prev, c_out, kernel_size, padding=kernel_size // 2)

    def _edges(self, l, B):
        ei, ew = getattr(self, self._ei[l]), getattr(self, self._ew[l])
        return batch_graph(ei, ew, self.num_nodes[l], B)

    def forward(self, x):
        batched = (x.dim() == 4)
        if batched:
            B, R, V, P = x.shape
            x = x.permute(0, 2, 3, 1).reshape(B * V * P, R).unsqueeze(1)   # (B*N0, 1, R)
        elif x.dim() == 3:
            B = 1
            R, V, P = x.shape
            x = x.permute(1, 2, 0).reshape(V * P, R).unsqueeze(1)          # (N0, 1, R)
        else:
            raise ValueError(f"expected (R,V,P) or (B,R,V,P), got shape {tuple(x.shape)}")

        # encoder
        skips = []
        for l in range(self.depth):
            ei, ew = self._edges(l, B)
            x = self.enc[l](x, ei, None, ew, None)
            skips.append(x)
            pi, pc = getattr(self, self._pi[l]), getattr(self, self._pc[l])
            x = graph_pool(x, pi, pc, self.num_nodes[l + 1], B)

        # bottleneck
        ei, ew = self._edges(self.depth, B)
        x = self.bottleneck(x, ei, None, ew, None)

        # decoder
        for i, l in enumerate(reversed(range(self.depth))):
            pi = getattr(self, self._pi[l])
            x = graph_unpool(x, pi, self.num_nodes[l + 1], B)   # back to level-l nodes
            x = torch.cat([x, skips[l]], dim=1)                 # concat skip on channels
            ei, ew = self._edges(l, B)
            x = self.dec[i](x, ei, None, ew, None)

        x = self.head(x)   # (M, c_out, R)

        if batched:
            x = x.reshape(B, V, P, self.c_out, R).permute(0, 3, 4, 1, 2)   # (B, c_out, R, V, P)
            if self.c_out == 1:
                x = x.squeeze(1)                                           # (B, R, V, P)
        else:
            x = x.reshape(V, P, self.c_out, R).permute(2, 3, 0, 1)         # (c_out, R, V, P)
            if self.c_out == 1:
                x = x.squeeze(0)                                           # (R, V, P)
        return x