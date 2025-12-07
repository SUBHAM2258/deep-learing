import os
from PIL import Image
import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


def image_to_patches(img: Image.Image, img_size=224, patch_size=16):
    img = img.convert('RGB')
    img = img.resize((img_size, img_size))
    arr = np.asarray(img).astype(np.float32) / 255.0
    patches = []
    h_blocks = img_size // patch_size
    w_blocks = img_size // patch_size
    for i in range(h_blocks):
        for j in range(w_blocks):
            patch = arr[i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size, :]
            patches.append(patch.reshape(-1))
    patches = np.stack(patches, axis=0)
    return patches  # shape (num_patches, patch_dim)


class GraphImageDataset(Dataset):
    """Dataset that converts images to graphs: nodes = patches, edges = kNN between patches."""

    def __init__(self, root_dir, transform=None, img_size=224, patch_size=16, k=8):
        self.root_dir = root_dir
        self.samples = []
        self.transform = transform
        self.img_size = img_size
        self.patch_size = patch_size
        self.k = k
        for label, sub in enumerate(['real', 'fake']):
            subdir = os.path.join(root_dir, sub)
            if not os.path.isdir(subdir):
                continue
            for fname in os.listdir(subdir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(subdir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path)
        patches = image_to_patches(img, img_size=self.img_size, patch_size=self.patch_size)
        # Normalize patches per-image
        mean = patches.mean(axis=1, keepdims=True)
        std = patches.std(axis=1, keepdims=True) + 1e-6
        patches = (patches - mean) / std

        # Build kNN graph among patches
        nbrs = NearestNeighbors(n_neighbors=min(self.k + 1, patches.shape[0]), metric='cosine').fit(patches)
        distances, indices = nbrs.kneighbors(patches)

        edge_index = []
        for i in range(indices.shape[0]):
            for j in indices[i, 1:]:  # skip self
                edge_index.append([i, int(j)])
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

        x = torch.tensor(patches, dtype=torch.float)
        y = torch.tensor([label], dtype=torch.long)

        data = Data(x=x, edge_index=edge_index, y=y)
        data.num_nodes = x.size(0)
        return data


if __name__ == '__main__':
    # simple sanity check
    ds = GraphImageDataset('data')
    if len(ds) > 0:
        d = ds[0]
        print(d)
