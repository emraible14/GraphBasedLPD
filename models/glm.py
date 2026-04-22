from torch_geometric.nn import GCNConv, SAGEConv
import torch.nn as nn
import torch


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
                x_agg += self.alpha_global * self.G_global(x_flat, global_edge_index, global_edge_weight)
        elif self.model_type == 'sage':
            x_agg = self.alpha_local * self.G_local(x_flat, local_edge_index)
            if self.include_global:
                x_agg += self.alpha_global * self.G_global(x_flat, global_edge_index)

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
    
class GLMNetwork(nn.Module):
    """
    Stacked GLM Network 
    """
    def __init__(self, R, c_hidden=16, kernel_size=7, num_modules=3, pool=False, k=4, include_global=False, model_type='gcn'):
        super().__init__()
 
        modules = []
        for i in range(num_modules):
            c_in = 1 if i == 0 else c_hidden
            c_out = c_hidden if i < num_modules - 1 else 1
            modules.append(GLMModule(c_in, c_out, R, kernel_size, pool, k, include_global, model_type))
 
        self.glm_modules = nn.ModuleList(modules)

    def forward(self, x, edge_index_local, edge_index_global, edge_weight_local=None, edge_weight_global=None):
        R, V, P = x.shape

        x = x.permute(1, 2, 0)      # (V, P, R)
        x = x.reshape(V * P, R)     # (N, R), N=num source positions
        x = x.unsqueeze(-1)         # (N, R, 1), add channel dim
        x = x.permute(0, 2, 1)      # (N, 1, R)

        for module in self.glm_modules:
            x = module(x, edge_index_local, edge_index_global, edge_weight_local, edge_weight_global)

        # go back to (N, R, C)
        x = x.permute(0, 2, 1)      # (N, R, 1)
        x = x.squeeze(-1)           # (N, R)
        x = x.reshape(V, P, R)      # (V, P, R)
        x = x.permute(2, 0, 1)      # (R, V, P)

        return x