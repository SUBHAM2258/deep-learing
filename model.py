import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, global_mean_pool


class PatchEncoder(nn.Module):
    """Learnable projection for flattened patches (non-CNN)."""

    def __init__(self, in_dim, emb_dim=128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, x):
        # x shape: [num_nodes, in_dim]
        return self.proj(x)


class GATClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels=128, heads=4, num_classes=2, patch_emb_dim=128):
        super().__init__()
        # patch encoder takes flattened patch dim -> patch_emb_dim
        self.patch_encoder = PatchEncoder(in_channels, emb_dim=patch_emb_dim)
        self.conv1 = GATConv(patch_emb_dim, hidden_channels, heads=heads, concat=True)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels // 2, heads=2, concat=True)
        self.lin = nn.Linear((hidden_channels // 2) * 2, 128)
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(128, num_classes)

    def forward(self, x, edge_index, batch):
        # x: raw flattened patch features
        x = self.patch_encoder(x)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.conv2(x, edge_index)
        x = F.elu(x)
        x = global_mean_pool(x, batch)
        x = F.relu(self.lin(x))
        x = self.dropout(x)
        x = self.out(x)
        return x
