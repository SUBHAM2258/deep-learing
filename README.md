# GNN-based Deepfake Image Detector

Overview
- This project provides a pipeline to detect deepfakes using a Graph Neural Network (GNN). Images are converted into patch graphs (nodes = non-overlapping image patches). A GNN (GAT) classifies each image as `real` or `fake` based on the patch graph.

Key points
- Uses patch-based graphs and a GNN; does NOT use CNNs.
- Requires a dataset arranged as `data/real/*.jpg` and `data/fake/*.jpg`.
- Uses PyTorch and PyTorch Geometric (PyG).

Quick setup (Windows PowerShell)
1. Create a virtual environment and activate it:
```
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```
2. Install dependencies. PyG has specific install instructions; follow the official guide at https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html for the correct `torch` and `torch-geometric` wheels for your CUDA/CPU configuration. As an example for CPU-only:
```
pip install torch torchvision
pip install torch-scatter -f https://data.pyg.org/whl/torch-1.12.0+cpu.html
pip install torch-sparse -f https://data.pyg.org/whl/torch-1.12.0+cpu.html
pip install torch-cluster -f https://data.pyg.org/whl/torch-1.12.0+cpu.html
pip install torch-spline-conv -f https://data.pyg.org/whl/torch-1.12.0+cpu.html
pip install torch-geometric
pip install -r requirements.txt
```

How to prepare data
- Place images under `data/real` and `data/fake`.
- Images will be resized to 224x224 and split into 16x16 patches (14x14 = 196 nodes per image).

Preparing real deepfake datasets (FaceForensics++, Celeb-DF)
- This repository includes helpers to extract frames and prepare datasets.
- If you have FaceForensics++ downloaded (see dataset sites for access and licensing), follow these steps:

1) Extract frames per video (ffmpeg recommended)

PowerShell example using `prepare_faceforensics.py` (recommended):
```
python prepare_faceforensics.py --source "C:\path\to\FaceForensics" --out data --per-video 50
```

If you prefer to extract frames from a single video, use `extract_frames.py`:
```
python extract_frames.py --input-video "video.mp4" --out-dir frames --step 30 --max-frames 100
```

Notes:
- `prepare_faceforensics.py` will try `ffmpeg` first (recommended). If `ffmpeg` is not available it will fall back to OpenCV (`opencv-python`).
- The scripts will place frames in `data/real/<video_id>/` and `data/fake/<video_id>/`.

Training on real datasets
- Once frames are prepared, you can either:
	- Use the PyG-based pipeline (`train.py`) for a GAT model (requires PyTorch Geometric), or
	- Use the PyG-free pipeline (`train_plain.py`) which works with plain PyTorch (slower/less feature rich).

Example PowerShell training commands
```
# PyG-free quick run (no extra install required)
python synthetic_data.py  # optional: to make a small test set
python train_plain.py --data-dir data --epochs 50 --batch-size 16 --augment

# PyG GAT pipeline (recommended if you can install PyG)
python train.py --data-dir data --epochs 50 --batch-size 16
```

Tips to reach high accuracy on real datasets
- Use larger per-video frame counts and more videos.
- Use ViT-based patch embeddings (non-CNN) — I can add a pretrained `timm`-based extractor.
- Balance classes and use cross-video validation (leave-one-source-out) to avoid overfitting to manipulation artifacts.
- Train longer (50–200 epochs) with OneCycleLR and weight decay; use model checkpointing and ensembling.


Run training
```
python train.py --data-dir data --epochs 20 --batch-size 8
```

Evaluate
```
python evaluate.py --data-dir data --checkpoint best_model.pt
```

Notes about accuracy
- I cannot guarantee a fixed accuracy number (like >=90%). Achieving >=90% depends on dataset size/quality, training time, hyperparameters, and domain of deepfakes.
- To approach 90%: use a large labeled dataset (FaceForensics++, Celeb-DF), strong augmentations, longer training, model ensembling, larger GNNs, and careful validation.

If you want, I can:
- Prepare a small synthetic dataset generator for quick experiments.
- Run a test training on a few images (if you provide sample images).
