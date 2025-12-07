import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchTransformerEncoder(nn.Module):
    """Per-graph transformer encoder for patches.

    This processes one graph (image) at a time using its patch tokens and returns per-patch embeddings.
    """

    def __init__(self, in_dim, emb_dim=256, n_layers=2, n_heads=4, max_patches=512):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, emb_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=n_heads, dim_feedforward=emb_dim*2, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pos_emb = nn.Parameter(torch.randn(max_patches, emb_dim) * 0.02)
        self.emb_dim = emb_dim

    def forward(self, x, batch_map):
        # x: [N, in_dim], batch_map: [N] with graph ids
        device = x.device
        num_graphs = int(batch_map.max().item()) + 1
        out_list = []
        for g in range(num_graphs):
            idx = (batch_map == g).nonzero(as_tuple=True)[0]
            xi = x[idx]  # [L, in_dim]
            L = xi.size(0)
            if L == 0:
                continue
            hi = self.in_proj(xi)  # [L, emb_dim]
            # add positional embeddings (slice first L positions)
            if L <= self.pos_emb.size(0):
                pos = self.pos_emb[:L].to(device)
            else:
                # repeat/truncate if needed
                repeats = (L + self.pos_emb.size(0) - 1) // self.pos_emb.size(0)
                pos = self.pos_emb.repeat(repeats, 1)[:L].to(device)
            hi = hi + pos
            hi = self.transformer(hi.unsqueeze(0)).squeeze(0)  # [L, emb_dim]
            out_list.append((idx, hi))
        # reassemble in original node order
        out = torch.zeros((x.size(0), self.emb_dim), device=device)
        for idx, hi in out_list:
            out[idx] = hi
        return out


class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim * 2, out_dim)

    def forward(self, x, edge_index):
        # edge_index: [2, E] with source->target
        if edge_index.numel() == 0:
            agg = torch.zeros_like(x)
        else:
            src, dst = edge_index[0], edge_index[1]
            agg = torch.zeros_like(x)
            agg.index_add_(0, dst, x[src])
            # compute degree for mean
            deg = torch.zeros(x.size(0), device=x.device).scatter_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
            deg = deg.clamp(min=1.0).unsqueeze(1)
            agg = agg / deg
        out = torch.cat([x, agg], dim=1)
        out = self.lin(out)
        return F.relu(out)


class PlainGNNClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, num_classes=2, patch_emb=256):
        super().__init__()
        self.encoder = PatchTransformerEncoder(in_dim, emb_dim=patch_emb, n_layers=2, n_heads=4)
        self.conv1 = GraphSAGELayer(patch_emb, hidden_dim)
        self.conv2 = GraphSAGELayer(hidden_dim, hidden_dim)
        self.conv3 = GraphSAGELayer(hidden_dim, hidden_dim)
        self.pool_lin = nn.Linear(hidden_dim, 256)
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(256, num_classes)

    def forward(self, x, edge_index, batch):
        # x: [N, in_dim]; edge_index: [2, E]; batch: [N] with graph ids
        # First compute transformer-based patch embeddings per graph
        h = self.encoder(x, batch)
        h = self.conv1(h, edge_index)
        h = self.conv2(h, edge_index)
        h = self.conv3(h, edge_index)
        # global mean pool per graph
        num_graphs = int(batch.max().item() + 1)
        sums = torch.zeros((num_graphs, h.size(1)), device=h.device)
        counts = torch.zeros((num_graphs, 1), device=h.device)
        sums.index_add_(0, batch, h)
        ones = torch.ones((h.size(0), 1), device=h.device)
        counts.index_add_(0, batch, ones)
        counts = counts.clamp(min=1.0)
        pooled = sums / counts
        pooled = F.relu(self.pool_lin(pooled))
        pooled = self.dropout(pooled)
        out = self.out(pooled)
        return out


if __name__ == '__main__':
    # simple sanity
    model = PlainGNNClassifier(16)
    x = torch.rand((10,16))
    edge = torch.tensor([[0,1,2,3],[1,2,3,4]])
    batch = torch.zeros(10, dtype=torch.long)
    out = model(x, edge, batch)
    print('out', out.shape)
