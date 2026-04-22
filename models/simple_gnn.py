import torch.nn as nn
from torch_geometric.nn import GCNConv
import torch

class SimpleGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, in_channels)

    def forward(self, x, edge_index, edge_weight):
        x = self.conv1(x, edge_index, edge_weight)
        x = torch.relu(x)
        x = self.conv2(x, edge_index, edge_weight)
        return x