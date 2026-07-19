# SHIFT

This repository contains implementation for paper **Beyond Isolation: Harmonizing State and Behavior Dynamics for Semi-Supervised Anomaly Detection on Dynamic Graphs**.

## Experiment Reproduce

Code is written in Python and the proposed model is implemented using PyTorch. To start training, use the following command:

```bash
python train.py --dataset_name bitcoinalpha --mask_label --mask_ratio 0.9 --omega1 0.5 --omega2 0.1
```

Before running the experiment, please download the datasets and place them in the `processed_data` directory.

## Requirements

- Python >= 3.8
- PyTorch >= 1.12
- NumPy
- SciPy
- tqdm
- scikit-learn
