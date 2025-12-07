import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors


class ViTGraphDataset(Dataset):
    """Dataset that uses a ViT extractor object to produce per-patch embeddings.

    The `extractor` must implement `extract(pil_image)` and return a numpy array of shape (num_patches, emb_dim) or a torch tensor.
    """

    def __init__(self, root_dir, extractor, k=8):
        self.root_dir = root_dir
        self.extractor = extractor
        self.samples = []
        self.k = k
        for label, sub in enumerate(['real', 'fake']):
            subdir = os.path.join(root_dir, sub)
            if not os.path.isdir(subdir):
                continue
            # allow images inside subdir or nested per-video dirs
            for root, _, files in os.walk(subdir):
                for fname in files:
                    if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.samples.append((os.path.join(root, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        feats = self.extractor.extract(img)
        if isinstance(feats, np.ndarray):
            patches = feats
        else:
            patches = feats.cpu().numpy()

        # Normalize patches
        mean = patches.mean(axis=1, keepdims=True)
        std = patches.std(axis=1, keepdims=True) + 1e-6
        patches = (patches - mean) / std

        nbrs = NearestNeighbors(n_neighbors=min(self.k + 1, patches.shape[0]), metric='cosine').fit(patches)
        distances, indices = nbrs.kneighbors(patches)

        edge_index = []
        for i in range(indices.shape[0]):
            for j in indices[i, 1:]:
                edge_index.append([i, int(j)])
                edge_index.append([int(j), i])
        import torch as _torch
        if len(edge_index) == 0:
            edge_index = _torch.empty((2,0), dtype=_torch.long)
        else:
            edge_index = _torch.tensor(edge_index, dtype=_torch.long).t().contiguous()

        x = torch.tensor(patches, dtype=torch.float)
        y = torch.tensor(label, dtype=torch.long)
        return {'x': x, 'edge_index': edge_index, 'y': y}


def collate_graphs(batch):
    # reuse collate from dataset_no_pyg to keep batch mapping
    from dataset_no_pyg import collate_graphs as _collate
    return _collate(batch)
