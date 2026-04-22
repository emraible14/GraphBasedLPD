from torch_geometric.nn import GCNConv, SAGEConv
import torch.nn as nn
import torch
from torch_geometric.data import Data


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
        
        N, c_out, R = x_filtered.shape

        # flatten for GNN
        x_flat = x_filtered.reshape(N, -1)   # (N, C*R)

        # Apply GNN to aggregate from neighboring source positions
        x_agg = self.alpha * self.G(x_flat, edge_index)

        # expand back out
        x_agg = x_agg.reshape(N, c_out, R)

        # Residual 1D convolutational layer in detector's dimension
        x_refined = self.f1(x_agg)
        x_out = self.relu1(x_refined + x_agg) 

        return x_out
    
class UGNet(nn.Module):
    """
    Stacked GLM Network 
    """
    def __init__(self, 
                 in_channels,
                 out_channels=1,
                 kernel_size=7,
                 features_start=32, 
                 num_layers=3, 
                 model_type='gcn'):
        super().__init__()
 
        self.glm_modules = nn.ModuleList()
        in_channels_ = in_channels
        for i in range(num_layers):
            # number of channels doubles in each iteration
            out_channels_ = features_start * 2**i
            self.glm_modules.append(GLMModule(in_channels_, out_channels_, num_rad, kernel_size, model_type))

            in_channels_ = out_channels_

        


    def forward(self, x: torch.Tensor):
        

        return x