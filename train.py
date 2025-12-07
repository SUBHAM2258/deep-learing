import argparse
import torch
from torch_geometric.loader import DataLoader
from graph_dataset import GraphImageDataset
from model import GATClassifier
import os


def train_epoch(model, loader, opt, device):
    model.train()
    total_loss = 0.0
    for data in loader:
        data = data.to(device)
        opt.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = torch.nn.functional.cross_entropy(out, data.y.view(-1))
        loss.backward()
        opt.step()
        total_loss += float(loss) * data.num_graphs
    return total_loss / len(loader.dataset)


def eval_model(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    per_class = {0: {'tp': 0, 'n': 0}, 1: {'tp': 0, 'n': 0}}
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            pred = out.argmax(dim=1)
            total += data.num_graphs
            correct += int((pred == data.y.view(-1)).sum())
            for t, p in zip(data.y.view(-1).tolist(), pred.tolist()):
                per_class[t]['n'] += 1
                if p == t:
                    per_class[t]['tp'] += 1
    acc = correct / total if total > 0 else 0.0
    class_acc = {k: (v['tp'] / v['n'] if v['n'] > 0 else 0.0) for k, v in per_class.items()}
    return acc, class_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, default='data')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    ds = GraphImageDataset(args.data_dir)
    if len(ds) == 0:
        print('No data found in', args.data_dir)
        return

    # simple split
    n = len(ds)
    train_n = int(0.7 * n)
    val_n = int(0.15 * n)
    test_n = n - train_n - val_n
    train_ds, val_ds, test_ds = torch.utils.data.random_split(ds, [train_n, val_n, test_n])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # infer input dim from one sample
    sample = ds[0]
    in_channels = sample.x.size(1)

    device = torch.device(args.device)
    model = GATClassifier(in_channels=in_channels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = 0.0
    best_path = 'best_model.pt'
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, opt, device)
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
