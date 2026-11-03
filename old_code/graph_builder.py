import numpy as np
import torch
from utils.scanners import Scanner


class GraphBuilder:
    """
    Builds the local (intra-plane, view-to-view) and global (inter-plane,
    same-view) edge sets for the GLM graph.

    NODE INDEXING CONVENTION
    ------------------------
    Nodes are flattened VIEW-major, plane-minor:

        node_index(v, p) = v * num_planes + p

    This MUST match the reshape used in GLMNetwork.forward:

        x = x.permute(1, 2, 0)   # (R, V, P) -> (V, P, R)
        x = x.reshape(V * P, R)  # row-major -> index = v * P + p

    """

    scan: Scanner
    num_views: int
    num_planes: int

    local_edge_index: torch.Tensor
    local_edge_weight: torch.Tensor

    global_edge_index: torch.Tensor
    global_edge_weight: torch.Tensor

    def __init__(self, scan: Scanner, angular_span: float = np.pi):
        """
        Args:
            scan: the scanner / geometry object.
            angular_span: total angular range covered by the views.
                Use np.pi for parallel-beam style sampling (views span pi),
                or 2*np.pi for a full circular / fan sweep. This sets the
                adjacent-view angular spacing used by the cosine edge weight.
        """
        self.scan = scan
        self.angular_span = angular_span

        self.num_views = scan.proj.lor_descriptor.num_views
        self.num_planes = scan.proj.lor_descriptor.num_planes

        edges_local, weights_local = self._build_local_edges()
        self.local_edge_index = torch.tensor(
            edges_local.T, dtype=torch.long, device=scan.scanner.dev
        )
        self.local_edge_weight = torch.tensor(
            weights_local, dtype=torch.float32, device=scan.scanner.dev
        )

        edges_global, weights_global = self._build_global_edges()
        self.global_edge_index = torch.tensor(
            edges_global.T, dtype=torch.long, device=scan.scanner.dev
        )
        self.global_edge_weight = torch.tensor(
            weights_global, dtype=torch.float32, device=scan.scanner.dev
        )

    def _node_index(self, v, p):
        """View-major, plane-minor flattening (matches GLMNetwork.forward)."""
        return v * self.num_planes + p

    def _build_local_edges(self):
        """
        Intra-plane edges: connect each view to its two circular neighbours
        within the same plane. Both directions are emitted, so the graph is
        symmetric (undirected).
        """
        edges = []
        weights = []

        # angular spacing between adjacent views -> cosine weight from eq. (5),
        # W(Ai, Aj) = cos(Aj - Ai). For dense sampling this is ~1.0.
        d_theta = self.angular_span / self.num_views
        weight = float(np.cos(d_theta))

        for p in range(self.num_planes):
            for v in range(self.num_views):
                i = self._node_index(v, p)
                for dv in (-1, 1):
                    v2 = (v + dv) % self.num_views  # circular neighbour
                    j = self._node_index(v2, p)
                    edges.append((i, j))
                    weights.append(weight)

        return np.asarray(edges, dtype=np.int64), np.asarray(weights, dtype=np.float32)

    def _build_global_edges(self):
        """
        Inter-plane edges: connect the SAME view across neighbouring planes.
        Edges are emitted in BOTH directions so the global graph is undirected
        """
        edges = []
        weights = []

        for p1 in range(self.num_planes):
            # ring indices spanned by plane p1
            r1a = self.scan.lor_desc.start_plane_index[p1]
            r1b = self.scan.lor_desc.end_plane_index[p1]

            for p2 in range(p1 + 1, self.num_planes):
                r2a = self.scan.lor_desc.start_plane_index[p2]
                r2b = self.scan.lor_desc.end_plane_index[p2]

                # neighbouring planes: start OR end ring within one step
                if abs(r1a - r2a) <= 1 or abs(r1b - r2b) <= 1:
                    for v in range(self.num_views):
                        i = self._node_index(v, p1)
                        j = self._node_index(v, p2)
                        # emit both directions -> undirected
                        edges.append((i, j))
                        edges.append((j, i))
                        weights.append(1.0)
                        weights.append(1.0)

        if len(edges) == 0:
            # keep shapes well-defined (2, 0) / (0,) when no global edges exist
            return (
                np.zeros((0, 2), dtype=np.int64),
                np.zeros((0,), dtype=np.float32),
            )

        return np.asarray(edges, dtype=np.int64), np.asarray(weights, dtype=np.float32)