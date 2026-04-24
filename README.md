# CNN Food101 Transfer Learning

A deep learning project that applies transfer learning and fine-tuning to classify 101 food categories using the Food101 dataset. Built as part of the Deep Learning course at the University of Technology Sydney.

## Results

| Model | Top-1 Accuracy | Top-5 Accuracy | Parameters |
|-------|---------------|----------------|------------|
| GoogLeNet (Transfer Learning) | 42.59% | 71.74% | 7.2M |
| MobileNet V3 (Transfer Learning) | 57.96% | 82.94% | 4.5M |
| ResNet50 (Transfer Learning) | 61.73% | 86.41% | 26.2M |
| ResNet50 - Fine-tuned Exp 1 (layer4) | 82.15% | 95.73% | 26.2M |
| ResNet50 - Fine-tuned Exp 2 (layer2,3,4) | **83.43%** | **96.11%** | 26.2M |

## Dataset

[Food101](http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz) — 101 food categories, 101,000 images (750 train / 250 test per class), all rescaled to a maximum side length of 512px.

## Project Structure

```
├── PartA.ipynb          # Transfer learning — GoogLeNet, MobileNet V3, ResNet50
├── PartB.ipynb          # Fine-tuning ResNet50 — 2 experiments
└── README.md
```

## Part A — Transfer Learning

Three pretrained CNN models were evaluated on Food101:

- **ResNet50** — 50-layer residual network with skip connections. Best performing model at 61.73% Top-1.
- **GoogLeNet** — Inception architecture with parallel convolution branches. Fastest to train but lowest accuracy at 42.59%.
- **MobileNet V3** — Lightweight depthwise separable convolutions. Best efficiency — 96% of ResNet50 performance with 83% fewer parameters.

Each model had its pretrained layers frozen and a new 3-layer classification head attached (FC: in → 1024 → 512 → 101).

## Part B — Fine-Tuning

Starting from the best Part A model (ResNet50, 61.73%), two fine-tuning experiments were run:

- **Experiment 1** — Unfreeze layer4 only. Learning rate: 0.0001. Result: **82.15%** (+20.42%)
- **Experiment 2** — Unfreeze layer2, layer3, layer4. Learning rate: 0.00005. Result: **83.43%** (+21.70%)

Key finding: unfreezing just the last residual block delivered the majority of the improvement. Unfreezing three blocks gave diminishing returns (only +1.28% extra) at significantly higher compute cost.

## Training Configuration

- Optimizer: AdamW (lr=0.001 Part A, 0.0001/0.00005 Part B), weight_decay=0.01
- Loss: CrossEntropyLoss with label_smoothing=0.1
- Scheduler: ReduceLROnPlateau (patience=2, factor=0.3)
- Early stopping: patience=3
- Gradient clipping: max_norm=1.0
- Batch size: 64, Image size: 224x224

## Setup

```bash
pip install torch torchvision matplotlib scikit-learn seaborn
```

Download the Food101 dataset and update the `DATA_DIR` path in each notebook.

## Tech Stack

- Python 3.11
- PyTorch (MPS — Apple Silicon)
- torchvision
- matplotlib, seaborn, scikit-learn
