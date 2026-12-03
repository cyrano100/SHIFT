# SHIFT

This repository contains implementation for paper **Beyond Isolation: Harmonizing State and Behavior Dynamics for Semi-Supervised Anomaly Detection on Dynamic Graphs**.

## Experiment Reproduce

To start training, use the following command:

```bash
python train.py --dataset_name bitcoinalpha --mask_label --mask_ratio 0.9
```

To handle large-scale temporal graph datasets, we optimize the TGN-style memory implementation by replacing full-memory copying with on-demand memory access and updates. This reduces per-batch overhead while preserving SHIFT's model architecture. For DGraph, use:

```bash
python train_dgraph.py --mask_label --mask_ratio 0.9
```

Before running the experiment, please download the datasets and place them in the `processed_data` directory.

## Requirements

- Python >= 3.8
- PyTorch >= 1.12
- NumPy
- SciPy
- tqdm
- scikit-learn
