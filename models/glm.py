import math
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
 
class _SpmmValueGrad(torch.autograd.Function):
    """out = A @ dense for a sparse A (num_out x M) with edge values w that need gradients
    (learned edge weights). Same forward as torch.sparse.mm; the backward also returns
        dw[e] = <d_out[dst_e], dense[src_e]>,
    computed in chunks of edges so a full per-edge tensor is never stored."""

    CHUNK = 4096        # edges per chunk in backward: ~CHUNK x B*C*R floats of temporary memory

    @staticmethod
    def forward(ctx, w, dense, edge_index, num_out):
        src, dst = edge_index                                  # flow source_to_target
        A = torch.sparse_coo_tensor(torch.stack([dst, src]), w, (num_out, dense.size(0)),
                                    check_invariants=False).coalesce()
        ctx.save_for_backward(w, dense, edge_index)
        ctx.num_out = num_out
        return torch.sparse.mm(A, dense)

    @staticmethod
    def backward(ctx, d_out):
        w, dense, edge_index = ctx.saved_tensors
        src, dst = edge_index
        dw = d_dense = None
        if ctx.needs_input_grad[1]:                            # A^T @ d_out, as torch.sparse.mm
            At = torch.sparse_coo_tensor(torch.stack([src, dst]), w, (dense.size(0), ctx.num_out),
                                         check_invariants=False).coalesce()
            d_dense = torch.sparse.mm(At, d_out)
        if ctx.needs_input_grad[0]:                            # one dot product per edge, in chunks
            dw = torch.empty_like(w)
            for s in range(0, w.numel(), _SpmmValueGrad.CHUNK):
                e = slice(s, s + _SpmmValueGrad.CHUNK)
                dw[e] = (d_out[dst[e]] * dense[src[e]]).sum(1)
        return dw, d_dense, None, None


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

    Wrap edges (edge_flip=True) must read a radially flipped and shifted copy of their
    source. Instead of fixing that per edge in message() (several E-sized tensors per
    layer), the K wrap sources are flipped once at node level, appended after the N
    real nodes, and the wrap edges are redirected to these extra source rows
    (PyG bipartite form). Only K extra rows of memory; message() becomes plain GCN.

    Learned edge weights (edge_type and type_weight given, see LearnedEdgeWeights): the
    weight of edge e becomes edge_weight[e] * type_weight[edge_type[e]]. Everything else is
    the same code (self-loops, gcn_norm, wrap edges); gcn_norm is recomputed every call so
    gradients reach type_weight, and _spmm then also returns gradients for the edge values.

    K-mapped edges (edge_kmap and kmats given): an edge with edge_kmap[e] = m does not pass
    its source row bin-to-bin but first maps it through the fixed R x R matrix kmats[m]
    (target bin <- window of source bins, e.g. the geometric window between views far
    apart). Like the wrap edges, this is done once per matrix at node level: a mapped copy
    of all source rows is appended as extra source nodes and the K-mapped edges are
    redirected to it, so the aggregation itself stays one sparse matmul. Wrap flips are
    applied first, then the matrix.
    """
 
    def __init__(self, add_self_loops: bool = True, cached: bool = False, use_sparse: bool = True):
        super().__init__(aggr="add", node_dim=1)
        self.add_self_loops = add_self_loops

        # Stores normalized graph after first call 
        self.cached = cached
        self._cache = None
        self._A = None

        self.use_sparse = use_sparse
 
    def _normalize(self, edge_index, edge_weight, edge_flip, num_nodes, dtype):
        dev = edge_index.device
        E = edge_index.size(1)
        
        # Define weights, 1's if no weights passed
        w = (torch.ones(E, device=dev, dtype=dtype) if edge_weight is None
             else edge_weight.to(device=dev, dtype=dtype))
        
        # Edge wrap flags, 1 if edge message must be mirrored and shifted
        flip = (torch.zeros(E, dtype=torch.bool, device=dev) if edge_flip is None
                else edge_flip.to(dev))
        
        # Add self-loops, must be done manually to keep flip aligned
        if self.add_self_loops:
            # Self-loops always have weight 1 and never need to be flipped
            loop = torch.arange(num_nodes, device=dev)
            edge_index = torch.cat([edge_index, torch.stack([loop, loop])], dim=1)
            w = torch.cat([w, torch.ones(num_nodes, device=dev, dtype=dtype)])
            flip = torch.cat([flip, torch.zeros(num_nodes, dtype=torch.bool, device=dev)])

        # Symmetric normalization of weights
        edge_index, w = gcn_norm(edge_index, w, num_nodes=num_nodes,
                                 add_self_loops=False, flow=self.flow, dtype=dtype)
        return edge_index, w, flip

    def forward(self, x, edge_index, edge_weight=None, edge_flip=None, flip_shift=0,
                edge_type=None, type_weight=None, edge_kmap=None, kmats=None):
        # x has shape (B, N, C, R)
        # edge_index has shape [2, E]

        # Learned edge weights: each edge gets the current learned weight of its type
        learned = type_weight is not None
        if learned:
            if self.cached:
                raise ValueError("cached=True stores fixed weights; use cached=False with learned edge weights")
            base = (torch.ones(edge_index.size(1), device=edge_index.device) if edge_weight is None
                    else edge_weight.float())
            edge_weight = base * type_weight.float()[edge_type]

        if self.cached and self._cache is not None:
            # Use cached edge_index and weights when graph is unchanging
            edge_index, w, wrap_src = self._cache
        else:
            # Normalize (float32 for learned weights: their gradients go through the degrees)
            edge_index, w, flip = self._normalize(edge_index, edge_weight, edge_flip, num_nodes=x.size(1),
                                                  dtype=torch.float32 if learned else x.dtype)

            if not bool(flip.any()):
                # No wrap edges (e.g. plane mode)
                wrap_src = None
            else:
                k = flip.nonzero().squeeze(1)                                       # indices of wrap edges
                src, dst = edge_index
                wrap_src = src[k]                                                   # original source node of each wrap edge
                src = src.clone()                                                   # make independent copy 
                src[k] = x.size(1) + torch.arange(k.numel(), device=src.device)     # redirect wrap edge srcs to virtual node N...N+K-1
                edge_index = torch.stack([src, dst])

            if self.cached:
                self._cache = (edge_index, w, wrap_src)

        x_src = x
        if wrap_src is not None:
            # Create virtual nodes with flipped data and concat with x
            x_wrap = _shift_bins(x.index_select(1, wrap_src).flip(-1), int(flip_shift))     # (B, K, C, R)
            x_src = torch.cat([x, x_wrap], dim=1)                                           # (B, N+K, C, R)

        if kmats is not None and edge_kmap is not None:
            # K-mapped edges: one mapped copy of all source rows per matrix, edges redirected to it
            km = edge_kmap.to(edge_index.device)
            if self.add_self_loops:                                       # _normalize appended N self-loops
                km = torch.cat([km, km.new_full((x.size(1),), -1)])
            M0 = x_src.size(1)
            mapped = [torch.einsum("bmcr,tr->bmct", x_src, K.to(x_src.dtype)) for K in kmats]
            x_src = torch.cat([x_src] + mapped, dim=1)                    # (B, M0 * (1 + #K), C, R)
            src, dst = edge_index
            edge_index = torch.stack([torch.where(km >= 0, src + (km + 1) * M0, src), dst])

        # Propagate messages 
        if self.use_sparse and x.device.type != "mps":
            # sparse matmul instead of PyG propagate to reduce memory
            out = self._spmm(x_src, edge_index, w, x.size(1))
        elif x_src is x:
            out = self.propagate(edge_index, x=x, edge_weight=w)
        else:
            out = self.propagate(edge_index, x=(x_src, x), edge_weight=w)
        
        # out: (B, N, C, R)
        return out  

    def _spmm(self, x_src, edge_index, w, num_out):
        """out[:, i] = sum_j A[i, j] x_src[:, j] as one sparse matmul, A = normalised
        adjacency (num_out x N+K). Never materialises per-edge tensors, and its backward
        (A^T @ grad) needs only A."""
        B, M, C, R = x_src.shape
        dt = torch.float32 if x_src.dtype in (torch.float16, torch.bfloat16) else x_src.dtype

        if w.requires_grad:
            # learned edge weights: same matmul, plus gradients w.r.t. the edge values
            dense = x_src.transpose(0, 1).reshape(M, B * C * R).to(dt)
            with torch.autocast(device_type=x_src.device.type, enabled=False):
                out = _SpmmValueGrad.apply(w.to(dt), dense, edge_index, num_out)
            return out.to(x_src.dtype).reshape(num_out, B, C, R).transpose(0, 1)

        key = (num_out, M, dt, edge_index.device)
        if self.cached and getattr(self, "_A", None) is not None and self._A[0] == key:
           A = self._A[1]
        else:
            src, dst = edge_index        # flow source_to_target
            A = torch.sparse_coo_tensor(torch.stack([dst, src]), w.to(dt), (num_out, M), 
                                        check_invariants=False).coalesce()
            if self.cached:
                self._A = (key, A)
        
        dense = x_src.transpose(0, 1).reshape(M, B * C * R).to(dt)
        with torch.autocast(device_type=x_src.device.type, enabled=False):
            out = torch.sparse.mm(A, dense)                     # (num_out, B*C*R)
        return out.to(x_src.dtype).reshape(num_out, B, C, R).transpose(0, 1)
    
    def message(self, x_j, edge_weight):
        return x_j * edge_weight.view(1, -1, 1, 1)

    def reset_cache(self):
        self._cache = None
        self._A = None


class LearnedEdgeWeights(nn.Module):
    """One learned positive weight per edge type of a learned SinoGraph (build_learned_graph).

    weight = exp(log_w), initialised to the same value for every type (no type favoured), so
    that the mean weighted degree of a node equals `init_degree` at the start (about the
    degree of the hand-set axial graphs). A weight driven towards 0 by the sparsity penalty
    removes that edge type; the self-loop (weight 1) keeps each node's own signal.
    """

    MAX_LOG = 3.0        # weights <= e^3 ~ 20 (keeps the normalisation well-conditioned)

    def __init__(self, type_keys, init_weight: float):
        super().__init__()
        self.keys = [tuple(k) for k in type_keys]
        self.init_weight = float(init_weight)
        self.log_w = nn.Parameter(torch.full((len(self.keys),), math.log(self.init_weight)))

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_w.clamp(max=self.MAX_LOG))

    def penalty(self) -> torch.Tensor:
        """Sparsity penalty: sum over edge types of weight / initial weight (= number of types at
        the start). A sum, not a mean, so every edge type costs the same in every experiment,
        whatever the size of its candidate set."""
        return (self.forward() / self.init_weight).sum()

    def table(self) -> dict:
        """{edge type: learned weight} for logging / analysis."""
        w = self.forward().detach().float().cpu().tolist()
        return {k: v for k, v in zip(self.keys, w)}


class SampleGroupNorm(nn.Module):
    """GroupNorm with statistics over ALL nodes of one sample (a whole sinogram), like the
    GroupNorm in the UNets. Relative intensities between views / planes are kept; only the
    overall scale and offset of each sample (per channel group) is normalised."""

    def __init__(self, num_groups: int, channels: int):
        super().__init__()
        self.gn = nn.GroupNorm(math.gcd(num_groups, channels), channels)   # groups must divide channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:                    # x: (B, N, C, R)
        B, N, C, R = x.shape
        y = self.gn(x.permute(0, 2, 1, 3).reshape(B, C, N * R))            # stats over (group, N, R)
        return y.reshape(B, C, N, R).permute(0, 2, 1, 3).to(x.dtype)


class GLMModule(nn.Module):
    """One GLM module: f0 (Conv1d+ReLU) -> ⊕ (graph) -> f1 (residual Conv1d+ReLU)."""
 
    def __init__(self, c_in, c_out, kernel_size, add_self_loops=True, cached=False, norm_groups=0):
        super().__init__()
 
 
        self.f0 = nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2)
        self.norm0 = SampleGroupNorm(norm_groups, c_out) if norm_groups else nn.Identity()
        self.relu0 = nn.ReLU()
        
        self.agg = GraphAggregate(add_self_loops, cached)
 
        self.f1 = nn.Conv1d(c_out, c_out, kernel_size, padding=kernel_size // 2)
        self.norm1 = SampleGroupNorm(norm_groups, c_out) if norm_groups else nn.Identity()
        self.relu1 = nn.ReLU()
 
    def forward(self, x, edge_index, edge_weight=None, edge_flip=None, flip_shift=0,
                edge_type=None, type_weight=None, edge_kmap=None, kmats=None):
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
                edge_type: torch.Tensor (E,) long, optional
                    edge type of every edge (learned graphs only)
                type_weight: torch.Tensor (T,), optional
                    learned weight of every edge type (LearnedEdgeWeights); None = fixed weights
                edge_kmap, kmats: optional, K-mapped edges (see GraphAggregate)
        '''
 
        B, N, C, R = x.shape
 
        # Plain 1D convolutional layer in detector's dimension
        x_filtered = self.f0(x.reshape(B * N, C, R)).reshape(B, N, -1, R)
        x_filtered = self.relu0(self.norm0(x_filtered))
        
        # Message passing step, aggregate from neighbors
        x_agg = self.agg(x_filtered, edge_index, edge_weight, edge_flip, flip_shift, edge_type, type_weight,
                         edge_kmap, kmats)
 
        # Residual 1D convolutational layer in detector's dimension
        x_refined = self.f1(x_agg.reshape(B * N, -1, R)).reshape(B, N, -1, R)
        x_out = self.relu1(self.norm1(x_refined) + x_agg)
 
        return x_out
 
 
class GLMNetwork(nn.Module):
    """Stack of GLM modules on (B, C, R, V, P) sinograms.
 
    linear_head=False (original): the last module maps to c_out and ends in ReLU,
        so the output is non-negative (sinogram denoising).
    linear_head=True: every module has c_hidden channels and a 1x1 Conv1d head maps
        to c_out with no activation (unless final_activation is given). Use this
        inside LPD, where the dual network outputs signed updates h <- h + net(.).
    edge_weights: optional LearnedEdgeWeights. With a learned graph (build_learned_graph),
        the graph's edge weights are learned: one weight per edge type, shared by all
        modules of this network.
    """

    def __init__(self, c_in=1, c_out=1, c_hidden=16, kernel_size=7, num_modules=3,
                 linear_head=False, final_activation=None, add_self_loops=True, cached=False, norm_groups=0,
                 edge_weights=None):
        super().__init__()
        self.edge_weights = edge_weights
 
        modules = []
        for i in range(num_modules):
            last = i == num_modules - 1
            modules.append(GLMModule(c_in if i == 0 else c_hidden,
                                     c_out if (last and not linear_head) else c_hidden,
                                     kernel_size,
                                     add_self_loops,
                                     cached,
                                     norm_groups))
        self.glm_modules = nn.ModuleList(modules)
        self.head = nn.Conv1d(c_hidden, c_out, kernel_size=1) if linear_head else None
        self.final_activation = final_activation() if final_activation is not None else None
 
    def forward(self, x, edge_index, edge_weight=None, edge_flip=None, flip_shift=0, edge_type=None,
                edge_kmap=None, kmats=None):
        B, C, R, V, P = x.shape
        x = x.permute(0, 3, 4, 1, 2).reshape(B, V * P, C, R)

        # learned graph: current weight of every edge type, the same for all modules
        type_weight = None
        if edge_type is not None:
            if self.edge_weights is None:
                raise ValueError("a learned graph (edge_type) needs GLMNetwork(edge_weights=LearnedEdgeWeights(...))")
            type_weight = self.edge_weights()

        for module in self.glm_modules:
            x = module(x, edge_index, edge_weight, edge_flip, flip_shift, edge_type, type_weight, edge_kmap, kmats)
 
        if self.head is not None:
            x = self.head(x.reshape(B * V * P, -1, R)).reshape(B, V * P, -1, R)
        if self.final_activation is not None:
            x = self.final_activation(x)
 
        return x.reshape(B, V, P, -1, R).permute(0, 3, 4, 1, 2)