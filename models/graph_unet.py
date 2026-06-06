from torch_geometric.nn import GCNConv, SAGEConv
import torch.nn as nn
import torch
from torch_geometric.data import Data
from torch_scatter import scatter


class GLMModule(nn.Module):
    def __init__(self, 
                 in_channels, 
                 out_channels, 
                 num_rad, 
                 kernel_size, 
                 model_type='gcn'):
        super().__init__()

        self.f0 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.relu0 = nn.ReLU()
        
        self.alpha = nn.Parameter(torch.tensor(0.1))

        self.model_type = model_type
        if self.model_type == 'gcn':
            self.G = GCNConv(out_channels * num_rad, out_channels * num_rad, add_self_loops=True, normalize=True)
        elif self.model_type == 'sage':
            self.G = SAGEConv(out_channels * num_rad, out_channels * num_rad, aggr='mean')

        self.f1 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.relu1 = nn.ReLU()

    def forward(self, x, edge_index):
        '''
            Args:
                x: torch.Tensor
                    Sinogram data with shape [N (source positions, V*P), c_in (channels), R (detector pixels)]
                edge_index: torch.Tensor
                    Graph connectivity (adjacency) representing the scanner geometry
        '''
        # Plain 1D convolutional layer in detector's dimension
        x_filtered = self.f0(x)
        x_filtered = self.relu0(x_filtered)
        
        N, C, R = x_filtered.shape

        # flatten for GNN
        x_flat = x_filtered.reshape(N, C * R)

        # Apply GNN to aggregate from neighboring source positions
        x_agg = self.alpha * self.G(x_flat, edge_index)

        # expand back out
        x_agg = x_agg.reshape(N, C, R)

        # Residual 1D convolutational layer in detector's dimension
        x_refined = self.f1(x_agg)
        x_out = self.relu1(x_refined + x_agg) 

        return x_out
    

class GraphPooling:
    def __init__(self, cluster_idx, reduce: str = 'mean'):
        """
        cluster_idx: (N_nodes,) maps each fine node → coarse node
        """
        self.reduce = reduce
        self.cluster_idx = cluster_idx

    def pool(self, x):
        # x: (N, C, R)
        return scatter(x, self.cluster_idx, dim=0, reduce=self.reduce)

    def unpool(self, x_coarse):
        # broadcast back
        return x_coarse[self.cluster_idx]
    
class GraphUNet(nn.Module):
    """
    Graph-based U-Net
    """
    def __init__(self, 
                 num_rad,
                 in_channels,
                 out_channels=1,
                 num_layers=3, 
                 features_start=32, 
                 kernel_size=3,
                 model_type='gcn'):
        super().__init__()
 
        self.pool = GraphPooling(cluster_indices)

        # Encoder
        self.enc0 = GLMModule(in_channels, features_start, num_rad, kernel_size, model_type)
        self.enc1 = GLMModule(features_start, features_start * 2, num_rad, kernel_size, model_type)

        # Bottleneck
        self.bottleneck = GLMModule(features_start * 2, features_start * 4, num_rad, kernel_size, model_type)

        # Decoder
        self.dec1 = GLMModule(features_start * 4, features_start * 2, num_rad, kernel_size, model_type)
        self.dec0 = GLMBlock(2 * c_hidden, 1, R)

        


    def forward(self, x: torch.Tensor):
        R, V, P = x.shape
        N = V * P

        # Flatten
        x = x.permute(1, 2, 0).reshape(N, R)
        x = x.unsqueeze(1)  # (N, 1, R)

        # Encode path
        x1 = self.enc0(x, self.edge_indices[0])

        x2 = self.pool.pool(x1, level=0)
        x3 = self.enc1(x2, self.edge_indices[1])

        # Bottleneck
        x4 = self.pool.pool(x3, level=1)
        x5 = self.bottleneck(x4, self.edge_indices[2])

        # Decoder path
        x6 = self.pool.unpool(x5, level=1)
        x6 = torch.cat([x6, x3], dim=1)             # skip connection
        x7 = self.dec1(x6, self.edge_indices[1])

        x8 = self.pool.unpool(x7, level=0)
        x8 = torch.cat([x8, x1], dim=1)             # skip connection
        x9 = self.dec0(x8, self.edge_indices[0])
        
        # reshape back
        x9 = x9.squeeze(1)
        x9 = x9.reshape(V, P, R).permute(2, 0, 1)

        return x