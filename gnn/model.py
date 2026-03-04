"""
Step 5: GNN Model Architecture
GCN (Graph Convolutional Network) for sector sentiment prediction.

Architecture:
  Input (8 nodes × 4 features) 
    → GCN Layer 1 (learn sector interactions)
    → ReLU
    → Dropout
    → GCN Layer 2 (deeper patterns)
    → ReLU
    → Linear (predict next week sentiment)
  Output (8 nodes × 1 prediction)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class SectorGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels=32, dropout=0.3):
        super(SectorGCN, self).__init__()

        # GCN layers - learn from graph structure
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

        # Output layer - predict sentiment
        self.linear = nn.Linear(hidden_channels, 1)

        self.dropout = dropout

    def forward(self, data):
        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        # GCN Layer 1
        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # GCN Layer 2
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)

        # Predict sentiment for each node
        x = self.linear(x)  # (8, 1)
        x = x.squeeze(-1)   # (8,)

        return x


class SectorGAT(nn.Module):
    """Graph Attention Network - alternative model for comparison."""
    def __init__(self, in_channels, hidden_channels=32, heads=4, dropout=0.3):
        super(SectorGAT, self).__init__()

        from torch_geometric.nn import GATConv

        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, dropout=dropout)
        self.linear = nn.Linear(hidden_channels, 1)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.elu(x)

        x = self.linear(x)
        x = x.squeeze(-1)

        return x
