import argparse
import torch
from torch_geometric.loader import DataLoader
from graph_dataset import GraphImageDataset
from model import GATClassifier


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
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    ds = GraphImageDataset(args.data_dir)
    if len(ds) == 0:
        print('No data found in', args.data_dir)
        return

    loader = DataLoader(ds, batch_size=args.batch_size)
    sample = ds[0]
    in_channels = sample.x.size(1)

    device = torch.device(args.device)
    model = GATClassifier(in_channels=in_channels).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    acc, class_acc = eval_model(model, loader, device)
    print('Overall acc:', acc)
    print('Class-wise acc: real(0)=', class_acc.get(0, 0.0), 'fake(1)=', class_acc.get(1, 0.0))


if __name__ == '__main__':
    main()
