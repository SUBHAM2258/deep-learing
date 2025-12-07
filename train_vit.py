import argparse
import torch
from torch.utils.data import DataLoader
from vit_dataset import ViTGraphDataset, collate_graphs
from model_plain import PlainGNNClassifier
from vit_extractor import ViTPatchExtractor
import os


def train_epoch(model, loader, opt, device, scheduler=None, use_focal=False, focal_gamma=2.0, alpha=None):
    model.train()
    total_loss = 0.0
    for batch in loader:
        data = {k: v.to(device) for k, v in batch.items()}
        opt.zero_grad()
        out = model(data['x'], data['edge_index'], data['batch'])
        # compute loss: focal or cross-entropy
        if use_focal:
            loss = focal_loss(out, data['y'], gamma=focal_gamma, alpha=alpha)
        else:
            loss = torch.nn.functional.cross_entropy(out, data['y'])
        loss.backward()
        opt.step()
        if scheduler is not None:
            try:
                scheduler.step()
            except Exception:
                pass
        total_loss += float(loss.detach()) * data['y'].size(0)
    return total_loss / len(loader.dataset)


def eval_model(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    per_class = {0: {'tp': 0, 'n': 0}, 1: {'tp': 0, 'n': 0}}
    with torch.no_grad():
        for batch in loader:
            data = {k: v.to(device) for k, v in batch.items()}
            out = model(data['x'], data['edge_index'], data['batch'])
            pred = out.argmax(dim=1)
            total += data['y'].size(0)
            correct += int((pred == data['y']).sum())
            for t, p in zip(data['y'].tolist(), pred.tolist()):
                per_class[t]['n'] += 1
                if p == t:
                    per_class[t]['tp'] += 1
    acc = correct / total if total > 0 else 0.0
    class_acc = {k: (v['tp'] / v['n'] if v['n'] > 0 else 0.0) for k, v in per_class.items()}
    return acc, class_acc


def focal_loss(inputs, targets, gamma=2.0, alpha=None):
    """Compute focal loss for multi-class logits.

    inputs: logits tensor shape [B, C]
    targets: long tensor shape [B]
    alpha: Tensor of shape [C] or None
    """
    ce = torch.nn.functional.cross_entropy(inputs, targets, reduction='none')
    pt = torch.exp(-ce)
    loss = ((1 - pt) ** gamma) * ce
    if alpha is not None:
        at = alpha[targets]
        loss = at * loss
    return loss.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, default='data')
    parser.add_argument('--model-name', type=str, default='vit_base_patch16_224')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--use-focal', action='store_true', help='Use focal loss for training')
    parser.add_argument('--focal-gamma', type=float, default=2.0, help='Focal loss gamma')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    extractor = ViTPatchExtractor(model_name=args.model_name, device=device, pretrained=True)
    ds = ViTGraphDataset(args.data_dir, extractor, k=8)
    if len(ds) == 0:
        print('No data found in', args.data_dir)
        return

    n = len(ds)
    train_n = int(0.7 * n)
    val_n = int(0.15 * n)
    test_n = n - train_n - val_n
    train_ds, val_ds, test_ds = torch.utils.data.random_split(ds, [train_n, val_n, test_n])

    # build a class-balanced sampler for training to mitigate class imbalance
    from torch.utils.data.sampler import WeightedRandomSampler
    labels = [s[1] for s in ds.samples]
    import numpy as np
    vals, counts = np.unique(labels, return_counts=True)
    class_count = {v: c for v, c in zip(vals, counts)}
    full_sample_weights = [1.0 / (class_count[label] if label in class_count else 1) for _, label in ds.samples]
    # train_ds is a Subset; map full weights to subset indices
    train_indices = train_ds.indices if hasattr(train_ds, 'indices') else list(range(len(train_ds)))
    train_weights = [full_sample_weights[i] for i in train_indices]
    sampler = WeightedRandomSampler(train_weights, num_samples=len(train_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, collate_fn=collate_graphs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate_graphs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, collate_fn=collate_graphs)

    # infer in_channels from extractor
    in_channels = extractor.embed_dim

    model = PlainGNNClassifier(in_dim=in_channels, hidden_dim=256, patch_emb=in_channels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    steps_per_epoch = max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)

    # prepare focal alpha if requested
    alpha = None
    if args.use_focal:
        # compute alpha per class as inverse frequency
        counts_map = {v: int(c) for v, c in zip(vals, counts)}
        max_cls = max(counts_map.keys())
        a = [0.0] * (max_cls + 1)
        for k in range(max_cls + 1):
            a[k] = float(sum(counts) / (counts_map.get(k, 1)))
        alpha = torch.tensor(a, dtype=torch.float).to(device)

    best_val = 0.0
    best_path = 'best_vit_model.pt'
    # If a saved checkpoint exists, load it to resume training from that model state
    if os.path.exists(best_path):
        try:
            model.load_state_dict(torch.load(best_path, map_location=device))
            print(f'Loaded checkpoint from {best_path}, resuming training')
        except Exception as e:
            print('Failed to load checkpoint:', e)
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, opt, device, scheduler, use_focal=args.use_focal, focal_gamma=args.focal_gamma, alpha=alpha)
        val_acc, val_class_acc = eval_model(model, val_loader, device)
        print(f'Epoch {epoch}: loss={loss:.4f} val_acc={val_acc:.4f} class_acc={val_class_acc}')
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), best_path)

    print('Training complete. Best val acc:', best_val)
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
        test_acc, test_class_acc = eval_model(model, test_loader, device)
        print('Test acc:', test_acc, 'class_acc:', test_class_acc)


if __name__ == '__main__':
    main()
