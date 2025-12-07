import os
from PIL import Image
import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch
from torch.utils.data import Dataset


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


class GraphImageDatasetNoPyG(Dataset):
    """Return plain tensors: x (num_nodes, feat), edge_index (2, num_edges), y (int).

    Supports optional on-the-fly augmentations: color jitter, gaussian blur, and JPEG compression simulation.
    """

    def __init__(self, root_dir, img_size=224, patch_size=16, k=8, augment=False):
        self.root_dir = root_dir
        self.samples = []
        self.img_size = img_size
        self.patch_size = patch_size
        self.k = k
        self.augment = augment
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
        if self.augment:
            img = self.apply_augment(img)
        patches = image_to_patches(img, img_size=self.img_size, patch_size=self.patch_size)
        # Normalize per-patch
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
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

        x = torch.tensor(patches, dtype=torch.float)
        y = torch.tensor(label, dtype=torch.long)
        return {'x': x, 'edge_index': edge_index, 'y': y}

    def apply_augment(self, img):
        # Random color jitter: multiplicative brightness/contrast per channel
        import random
        # small chance to apply each augmentation
        if random.random() < 0.5:
            # brightness/contrast by scaling pixel values
            arr = np.asarray(img).astype(np.float32)
            factor = 0.8 + random.random() * 0.4
            arr = np.clip(arr * factor, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
        if random.random() < 0.3:
            try:
                from PIL import ImageFilter
                img = img.filter(ImageFilter.GaussianBlur(radius=random.random() * 1.5))
            except Exception:
                pass
        if random.random() < 0.3:
            # simulate JPEG compression by saving to bytes with random quality
            try:
                from io import BytesIO
                q = random.randint(40, 95)
                buf = BytesIO()
                img.save(buf, format='JPEG', quality=q)
                buf.seek(0)
                img = Image.open(buf).convert('RGB')
            except Exception:
                pass
        return img


def collate_graphs(batch):
    # batch: list of dicts
    xs = []
    edge_idxs = []
    ys = []
    node_offset = 0
    for item in batch:
        x = item['x']
        ei = item['edge_index']
        ys.append(item['y'].unsqueeze(0))
        xs.append(x)
        if ei.numel() == 0:
            edge_idxs.append(ei)
        else:
            edge_idxs.append(ei + node_offset)
        node_offset += x.size(0)

    x_all = torch.cat(xs, dim=0)
    if len(edge_idxs) == 0:
        edge_all = torch.empty((2,0), dtype=torch.long)
    else:
        edge_all = torch.cat(edge_idxs, dim=1)
    y_all = torch.cat(ys, dim=0)
    # Create batch mapping for pooling: for each node, which graph it belongs to
    batch_map = []
    for i, item in enumerate(batch):
        n = item['x'].size(0)
        batch_map.extend([i] * n)
    batch_map = torch.tensor(batch_map, dtype=torch.long)
    return {'x': x_all, 'edge_index': edge_all, 'y': y_all, 'batch': batch_map}


if __name__ == '__main__':
    ds = GraphImageDatasetNoPyG('data')
    if len(ds) > 0:
        item = ds[0]
        print('sample keys:', item.keys())
