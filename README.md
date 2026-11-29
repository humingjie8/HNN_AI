# HNN: Hippocampus-Inspired Heterogeneous-Timescale Continual Learning

This repository implements a hippocampus-inspired continual learning paradigm (**HNN**) built on a modular, plug-and-play regularization engine (`continual/`), unified across both **visual classification (R-CIFAR-100 / S-CIFAR-100)** and **multi-center medical image segmentation (PolypGen2021)**.

## Core Idea

Biological memory cells in the hippocampus encoding the **same experience** exhibit **heterogeneous time constants (decay rates)**: core memory traces decay slowly to preserve long-term stability, while less critical traces decay quickly to free capacity for new learning.

Instead of freezing all parameters forever (**EWC**, $\tau = \infty$) or decaying an entire task with a single uniform rate (**Online-EWC**, $\tau_m = \tau_0$), `HippocampalConsolidator` assigns **parameter-wise heterogeneous time constants** $\tau_{k,m} \in [\tau_{\min}, \tau_{\max}]$ mapped smoothly from each parameter's importance (Fisher or MAS), dynamically updates retention $\alpha_{k,m}(\tilde{t}) = \exp(-\Delta t / \tau_{k,m})$ during training, and aggregates all historical tasks into an **$O(1)$-memory exact multi-anchor penalty**.

---

## Project Structure

```text
HNN/
├── configs/
│   └── config.py             # Unified CLI arguments for all datasets, models, and CL methods
├── continual/                # Plug-and-play continual learning core (model- & task-agnostic)
│   ├── importance.py         # Importance estimators: Fisher (EWC) and MAS
│   └── hippocampal.py        # HippocampalConsolidator (BP / EWC / Online-EWC / HNN)
├── models/
│   ├── cifar_net.py          # Multi-head 32x32 AlexNetCIFAR & ResNet18CIFAR
│   ├── pranet_cl.py          # Multi-head PraNet with Res2Net-50 backbone
│   ├── res2net_v1b.py        # Res2Net backbone
│   └── unet.py               # Multi-head depthwise-separable UNet
├── data/
│   ├── cifar100_dataset.py   # R-CIFAR-100 (random) & S-CIFAR-100 (20 superclasses)
│   └── polyp_dataset.py      # Multi-center polyp segmentation DataLoaders
├── utils/
│   ├── losses.py             # Weighted BCE + IoU structure loss
│   ├── metrics.py            # Segmentation metrics (Dice/IoU/MAE/S-measure/E-measure)
│   └── common.py             # Seed, device, LR schedule, AvgMeter, CL metrics (AAC/BWT/FWT)
├── train.py                  # Unified training entry point (--dataset & --model configurable)
├── test.py                   # Segmentation inference & overlay visualization
└── evaluate.py               # Segmentation quantitative evaluation & CL matrix summary
```

---

## Quick Start

### 1. Visual Classification: CIFAR-100 (Auto-Evaluates AAC / BWT / FWT)

Default settings for `--dataset cifar100`: `alexnet_cifar`, 20 tasks (5 classes/task), 20 epochs/task, batch size 64, lr `1e-3`.

```bash
# R-CIFAR-100 (random 20-task split) with HNN
python train.py --dataset cifar100 --cifar_split random --data_root ./datasets \
    --method HNN --importance fisher --tau_min 0.5 --tau_max 20.0 --tau_gamma 2.0 --lambda_cl 1e4

# S-CIFAR-100 (20 semantic superclasses, stronger negative transfer) with HNN
python train.py --dataset cifar100 --cifar_split superclass --data_root ./datasets \
    --method HNN --tau_min 0.5 --tau_max 20.0 --lambda_cl 1e4

# Switch model to ResNet-18 or switch CL baselines (BP / EWC / Online-EWC)
python train.py --dataset cifar100 --model resnet18_cifar --method Online-EWC --tau_uniform 2.0 --lambda_cl 1e4
```

Outputs are automatically saved under `snapshots/<exp_name>/<method>/<timestamp>/`, including `acc_matrix.csv`, `cl_summary.csv` (`AAC`, `BWT`, `FWT`), `tau_stats.csv`, and `loss_history.csv`.

---

### 2. Multi-Center Medical Segmentation: PolypGen2021

Default settings for `--dataset polyp`: `pranet`, 40 epochs/task, batch size 8, lr `1e-4`.

```bash
# Train (switch --method among BP / EWC / Online-EWC / HNN)
python train.py --dataset polyp --data_root /path/to/PolypGen2021_MultiCenterData_v3 \
    --method HNN --importance fisher --tau_min 0.5 --tau_max 20.0 --tau_gamma 2.0 --lambda_cl 1e5

# Inference & Evaluation
python test.py --data_root /path/to/PolypGen2021_MultiCenterData_v3 \
    --weights_dir snapshots/PraNet_Res2Net/HNN/<timestamp> --method HNN
python evaluate.py --data_root /path/to/PolypGen2021_MultiCenterData_v3 \
    --weights_dir snapshots/PraNet_Res2Net/HNN/<timestamp> --method HNN
```
