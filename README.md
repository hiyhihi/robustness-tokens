# Robustness Tokens under Adaptive Attack

**Evaluating a Parameter-Efficient Defense for Frozen Vision Foundation Models**

Official code and dataset split manifests for evaluating Robustness Tokens on frozen Vision Transformer backbones (DINOv2 and DeiT-III) across feature-space, classification, and semantic segmentation tasks.

## Repository Structure

```text
.
├── splits/                  # Fixed image lists and crop coordinates
│   ├── imagenet/
│   │   ├── train_seed0.csv  # 2,400 ImageNet-train samples per seed (800 DINOv2 / 2,400 DeiT-III)
│   │   ├── train_seed1.csv
│   │   ├── train_seed2.csv
│   │   ├── e1.txt           # 10,000 ImageNet-val evaluation subset (E1)
│   │   └── wnids.txt        # 1,000 ImageNet WordNet IDs
│   └── ade20k/
│       └── validation_seed0.csv  # Fixed 518x518 validation crops (P-seg)
├── src/
│   ├── common.py            # Shared constants, seeding, and checksum helpers
│   ├── models/              # DINOv2 (±reg), DeiT-III, and LoRA wrappers
│   ├── data/                # Local and streaming ImageNet loaders and transforms
│   ├── attacks/             # Fixed-step L-infinity feature-space PGD
│   ├── training/            # Token training and training-curve plotting
│   ├── downstream/          # ImageNet classification (PGD-CE, AutoAttack) & ADE20K segmentation
│   ├── ablations/           # Token ablations and matched-budget baselines
│   └── analysis/            # Statistical tests, efficiency benchmarking, and mechanism analysis
└── tests/                   # Offline unit tests
```

## Setup

Python 3.10+ with a matching PyTorch and `torchvision` installation is required:

```bash
pip install -r requirements.txt
```

## Usage

All modules are run from the repository root via `python -m`:

- **Token training, cost, curves, and mechanism analysis**
  ```bash
  python -m src.training --help
  python -m src.training.stream --help
  ```
- **Downstream classification and semantic segmentation**
  ```bash
  python -m src.downstream --help
  ```
- **Ablations and matched-budget baselines**
  ```bash
  python -m src.ablations --help
  ```
- **Statistical analysis (McNemar and BCa paired bootstrap)**
  ```bash
  python -m src.analysis.statistics --help
  ```
- **A2 feature robustness and A4 attack strength (An Thanh)**
  ```bash
  python -m src.feature_robustness --help
  python -m src.feature_robustness a2 --smoke --output results/a2_a4_smoke
  python -m src.feature_robustness a4 --smoke --output results/a2_a4_smoke
  ```
  See [A2/A4 instructions](docs/task_a2_a4.md) for A1 artifact handoff,
  E1 inputs, full commands, attack definitions, and Table 4/6 / Figure 3/7 exports.

## Datasets

ImageNet-1K and ADE20K are not redistributed in this repository. Use the lists in `splits/` with your local copies of [ImageNet-1K](https://www.image-net.org/challenges/LSVRC/2012/) and [ADE20K](https://groups.csail.mit.edu/vision/datasets/ADE20K/), or stream the recorded training subsets via `src.training.stream`.

## Tests

```bash
pytest
```

## License

This repository is released under the [MIT License](LICENSE).
