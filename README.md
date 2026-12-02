# GitHub repo:
https://github.com/peterzsula/CV_ass_2

# CV Assignment 2: CIFAR-10 robustness (ResNet-18, EfficientNet-B0, ViT-Ti/16)

This project compares three image classifiers on CIFAR-10: one CNN trained from scratch, one pretrained CNN, and one pretrained Vision Transformer. Each model is tested on clean images, grayscale images, images with Gaussian noise, and images with a black square covering the centre.

## Models

| Model | Training | Epochs | Hardware |
|---|---|---|---|
| ResNet-18 | from scratch, 32×32 input | 5 | Mac CPU |
| ResNet-18 | external pretrained checkpoint (`checkpoints/best_model.pth`, 224 px), eval only | – | – |
| EfficientNet-B0 (ImageNet) | linear probe / full fine-tune (lr 3e-4) | 5 / 8 | Colab T4 |
| ViT-Ti/16 (AugReg IN-21k) | linear probe / full fine-tune, 224 px | 5 / 5 | RTX 3050 laptop |

## Evaluation conditions
- **Data split:** 45k train / 5k validation (500 images per class, stored in `splits.npz`, seed 0) / 10k test.
- **Test conditions:** clean, grayscale, Gaussian noise with σ ∈ {0.02, 0.05, 0.1, 0.2}, and central occlusion. The occlusion is a black 10×10 square in the middle of the 32×32 image (about 10% of the area), applied before upscaling.
- **Metrics:** accuracy, macro-F1, per-class accuracy, and the confusion matrix.
- **Cost:** parameter count, FLOPs, CPU latency at batch size 1 and 64, training time, and peak RAM/VRAM.

## Results (test set)

| Model | Clean | Occluded | σ=0.1 | Params |
|---|---|---|---|---|
| ResNet-18 scratch | 72.51 | 51.69 | 28.97 | 11.2M |
| ResNet-18 pretrained (ext.) | 93.11 | 62.13 | 39.08 | 11.2M |
| EfficientNet-B0 linear | 80.62 | 62.54 | 18.55 | 4.0M |
| EfficientNet-B0 full | 96.98 | 83.17 | 24.19 | 4.0M |
| ViT-Ti/16 linear | 92.12 | 79.04 | 34.03 | 5.5M |
| ViT-Ti/16 full | **97.56** | **88.45** | **43.72** | 5.5M |

Full numbers are in `results/*.json` and in the report (`report_v3/main.tex`).

## Layout
```
CV_assignment_2_everything included.ipynb   main notebook: data, harness, all 3 models, evaluation, comparison (sec. 14)
train_vit_tiny.py         stand-alone ViT-Ti/16 training script (same data/harness as the notebook)
eval_occlusion.py         occlusion eval of the saved ViT checkpoints -> results/occlusion_vit_ti16_*.json
visualize_conditions.py   grid of test images under every condition -> conditions_grid.jpg
splits.npz                fixed train/val indices
checkpoints/              trained weights (*_best.pt) + external best_model.pth
results/                  one JSON per run: metrics per condition, confusion matrices, cost, training history
figures_vit5ep/           figures for the 5-epoch ViT runs
fingers/                  figures used in the presentation
```

## Setup
```bash
pip install torch torchvision timm numpy pandas matplotlib seaborn psutil
```
Put the CIFAR-10 python batches in `cifar-10-batches-py/` (this folder is git-ignored). Download them from https://www.cs.toronto.edu/~kriz/cifar.html.

## Running
- **Notebook:** run the cells top to bottom. Every training cell checks `checkpoints/<name>_best.pt` first: if the weights exist it loads them, otherwise it trains. With the checkpoints in place, the notebook only evaluates.
- **ViT training:**
  ```bash
  python train_vit_tiny.py --img 224 --mode full   --epochs 5 --bs 64 --machine gpu-laptop
  python train_vit_tiny.py --img 224 --mode linear --epochs 5 --bs 64 --machine gpu-laptop
  python eval_occlusion.py --machine gpu-laptop
  ```
- On Windows, run with `NUM_WORKERS = 0`, and import `torch` before `pandas` to avoid WinError 1114.

## Notes
- **Training time:** wall-clock times come from different hardware, so compare them only within the same machine. All CPU latencies were measured on the same laptop.
- **EfficientNet-B0 history:** the training history comes from the Colab run (it isn't stored in the local JSONs).
