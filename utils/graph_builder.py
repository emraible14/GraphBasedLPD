import numpy as np
import torch
from utils.scanners import Scanner

class GraphBuilder:

    scan: Scanner
    num_views: int
    num_planes: int

    local_edge_index: torch.Tensor
    local_edge_weight: torch.Tensor

    global_edge_index: torch.Tensor
    global_edge_weight: torch.Tensor
    
    def __init__(self, scan: Scanner):

        self.scan = scan
        
        self.num_views = scan.proj.lor_descriptor.num_views
        self.num_planes = scan.proj.lor_descriptor.num_planes

        edges_local, weights_local = self._build_local_edges()
        self.local_edge_index = torch.tensor((edges_local).T, dtype=torch.long, device=scan.scanner.dev)
        self.local_edge_weight = torch.tensor(weights_local, dtype=torch.float32, device=scan.scanner.dev)

        edges_global, weights_global = self._build_global_edges()
        self.global_edge_index = torch.tensor((edges_global).T, dtype=torch.long, device=scan.scanner.dev)
        self.global_edge_weight = torch.tensor(weights_global, dtype=torch.float32, device=scan.scanner.dev)


    def _build_local_edges(self):
        """
            Build subgraph connections. 
        """
        edges = []
        weights = []

        for p in range(self.num_planes):
            for v in range(self.num_views):
                i = p * self.num_views + v          # index for current view in sinogram 

                # only directly adjacent circular neighbors
                for dv in [-1, 1]:
                    if dv == 0:
                        continue 

                    v2 = (v + dv) % self.num_views  # adjacent view
                    j = p * self.num_views + v2     # index for adjacent view
                    
                    # cosine weight between view angles
                    weight = np.cos(abs(dv) * np.pi / self.num_views)

                    edges.append((i, j))
                    weights.append(weight)

        return np.array(edges), np.array(weights)

    def _build_global_edges(self):
        edges = []
        weights = []

        counter = 0
        for p1 in range(self.num_planes):
            # indices for plane 1
            r1a, r1b = self.scan.lor_desc.start_plane_index[p1], self.scan.lor_desc.end_plane_index[p1]

            for p2 in range(p1, self.num_planes):
                # indices for plane 2
                r2a, r2b = self.scan.lor_desc.start_plane_index[p2], self.scan.lor_desc.end_plane_index[p2]

                if (r1a == r2a and r1b == r2b):
                    # inner plane edges covered in local graph construction
                    continue

                # if both planes fall within the ring difference span
                max_diff = max(abs(r1a - r2a), abs(r1b - r2b))

                if max_diff <= (self.scan.MAX_RING_DIFFERENCE * 2):
                    for v in range(self.num_views):
                        i = p1 * self.num_views + v
                        j = p2 * self.num_views + v

                        weight = np.exp(-max_diff)

                        edges.append((i, j))

                        weights.append(weight)
                # else:
                    # print("counter" + str(counter))
                counter += 1

        return np.array(edges), np.array(weights)


    # def build_weighted_graph_from_angles(self, sigma=0.1):
    #     """
            
    #         Args:
    #             sigma: float
                    
                
    #     """
    #     angles = np.linspace(0, np.pi, self.num_angles, endpoint=False)
    #     edges = []
    #     weights = []

    #     # sino is (R, V) (radial bins, views)
    #     # we want each V nodes each consisting of R features
    #     x = self.sino.permute(1, 0)  # (V, R)

    #     for i in range(self.num_angles):
    #         for j in range(self.num_angles):
    #             if i == j:
    #                 continue # ignore self-connections

    #             dtheta = np.abs(angles[i] - angles[j])
    #             dtheta = min(dtheta, np.pi - dtheta)  # circular distance
                
    #             weight = np.exp(-(dtheta**2) / (2 * sigma**2)) # use Gaussian kernel

    #             if weight > 1e-3:  # sparsify
    #                 edges.append((i, j))
    #                 weights.append(weight)

    #     edge_index = torch.tensor(np.array(edges).T, dtype=torch.long, device=self.sino.device)
    #     edge_weight = torch.tensor(np.array(weights), dtype=torch.float32, device=self.sino.device)

    #     return x, edge_index, edge_weight
