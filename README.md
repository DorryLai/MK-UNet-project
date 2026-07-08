# MK-UNet Course Project Public

Public showcase version of a course project based on `MK-UNet`, organized around ACDC cardiac MRI multi-class segmentation.

## What This Repository Shows

- source-level reproduction work based on the official MK-UNet codebase
- ACDC-oriented training pipeline adaptation
- a lightweight improved variant with:
  - Deep Supervision
  - GELU activation
  - Decoder Dropout
- experiment summaries, comparison plots, and analysis notes

## Official Source

- Official repository: [SLDGroup/MK-UNet](https://github.com/SLDGroup/MK-UNet)
- Paper: `MK-UNet: Multi-kernel Lightweight CNN for Medical Image Segmentation`
- Venue: `ICCV 2025 Workshops (CVAMD)`
- arXiv: [2509.18493](https://arxiv.org/abs/2509.18493)

See [references/PROVENANCE.md](./references/PROVENANCE.md) for provenance notes.

## Repository Layout

```text
GitHub_public/
├── comparison/
├── references/
├── results_improved/
├── results_original/
├── utils/
├── mkunet_network.py
├── mkunet_network_improved.py
├── train_original.py
├── train_original_acdc.py
├── requirements.txt
└── DATASET_AND_FILES.md
```

## Verified Result Summary

These values are copied from the current local project result summary files:

| Metric | Original MK-UNet | Improved MK-UNet |
|---|---:|---:|
| Best Val Dice | 0.8012 | 0.8256 |
| Best Val IoU | 0.6680 | 0.7031 |
| Final Train Loss | 0.2185 | 0.1892 |
| Best Epoch | 78 | 93 |
| Params (M) | 0.316 | 0.316 |

Detailed CSV logs are stored in:

- [results_original/training_log.csv](./results_original/training_log.csv)
- [results_improved/training_log.csv](./results_improved/training_log.csv)

## What Is Intentionally Omitted

This public version excludes:

- local dataset files
- local Python environment folders
- large model checkpoint files
- drafting-only private writing materials

See [DATASET_AND_FILES.md](./DATASET_AND_FILES.md) for details.

## Reproduction Notes

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install PyTorch separately according to your CPU/CUDA environment.

Prepare the ACDC dataset manually with the expected structure:

```text
dataset_acdc/
├── train/
│   ├── images/
│   └── masks/
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

Run training:

```bash
python train_original_acdc.py
```
