# HNN_AI — Unified Continual Learning Platform

An **algorithm-centric** continual learning framework unifying:
1. **Class / Task-Incremental Visual Classification** (`R-CIFAR-100`, `S-CIFAR-100`, plus optional `Kvasir` / `ImageNet-32` dataloaders)
2. **Domain-Incremental Visual Classification** (`CLEAR-100` 11 temporal buckets × 100 classes with `ResNet18` / `ResNet50` / `ConvNeXt-Tiny`)
3. **Domain-Incremental Medical Image Segmentation** (`PolypGen2021` multi-center with `PraNet` / `PraNet-CL` / `PraNet-Elite` / `UNET`)

Every continual learning algorithm lives in `src/algorithms/` and is completely decoupled from datasets, models, losses, and training loops — write or refine an algorithm once and evaluate it seamlessly across CIFAR-100, CLEAR-100, and PolypGen.

---

## Architecture Overview

```text
E:\HNN_AI\
├── assets/vo2_curves/              # Fitted VO2 10-curve & 2D continuous relaxation parameters
├── configs/
│   ├── algorithms/                 # Algorithm & ablation YAMLs (shared across all benchmarks)
│   ├── benchmarks/                 # cifar100_cil.yaml, clear100_dil.yaml, polypgen_dil.yaml
│   └── suites/                     # Shared-Task-0 fair comparison suites
├── src/
│   ├── algorithms/                 # Core CL algorithm library (task- & model-agnostic)
│   │   ├── base.py                 # BaseCLAlgorithm lifecycle hooks
│   │   ├── param_filter.py         # Exclude multi-heads / resnet.fc / optional BN layers
│   │   ├── importance.py           # Diagonal Fisher & MAS estimators
│   │   ├── plasticity.py           # Orthogonal LowFisherReinit plugin (attach to any algo)
│   │   ├── baselines.py            # finetune(bp), random_init, ewc(sum/mean), online_ewc
│   │   ├── hnn_power.py            # hnn_power (aliases: hnnv2, ewc_vo2)
│   │   ├── hnn_rank.py             # hnn_rank  (alias: hnn)
│   │   ├── ewc_vo2_curve.py        # ewc_vo2_curve (10-curve discrete & 2D continuous surface)
│   │   └── variants/               # hippocampal_tau (hnn_tau)
│   ├── benchmarks/
│   │   ├── base.py                 # Unified ContinualBenchmark, TaskSplit, TaskAdapter
│   │   ├── classification/         # CIFAR-100, CLEAR-100 + CNN / ResNet / ConvNeXt backbones
│   │   └── segmentation/           # PolypGen + PraNet / PraNetElite / UNET + structure_loss + metrics
│   ├── engine/
│   │   ├── trainer.py              # Unified single-task trainer (AMP, schedulers, best-ckpt)
│   │   ├── runner.py               # ContinualRunner & shared-Task-0 SuiteRunner
│   │   └── metrics.py              # R[t, j] matrix, AAC, BWT, Forgetting, FWT
│   └── utils/                      # Registry, YAML composition, seeding, checkpoint helpers
├── scripts/
│   ├── train.py                    # Single-method continual learning run
│   ├── compare.py                  # Shared-Task-0 multi-method comparison suite
│   └── eval_seg.py                 # Full PraNet metrics (Dice/IoU/MAE/Sm/Em/WFb)
├── analysis/
│   ├── classification/             # Grad-CAM, Loss Landscape, Fisher, t-SNE scripts
│   ├── segmentation/               # Weight trajectory, Fisher view, Loss Landscape, HNN Notebook
│   └── vo2_fitting/                # VO2 curve fitting notebook
├── pretrained/                     # (.gitignore) Res2Net pretrained weights
├── data/                           # (.gitignore) Datasets
└── runs/                           # (.gitignore) Auto-archived experiment results
```

---

## Registered Algorithms

| Name (Aliases) | Description |
| :--- | :--- |
| `finetune` (`bp`) | Sequential fine-tuning without regularization |
| `random_init` | Re-initializes managed backbone weights before each new task |
| `ewc` | Standard EWC (`agg: sum \| mean`) |
| `online_ewc` | Uniform decay Online-EWC (`F <- gamma * F_old + F_new`) |
| `hnn_power` (`hnnv2`, `ewc_vo2`) | Importance-selective power decay (`linear` / `exponential`, `mean` / `sum`) |
| `hnn_rank` (`hnn`) | Rank-based linear Fisher decay (`decay_upper -> decay_floor`) |
| `ewc_vo2_curve` (`vo2_curve`) | VO2 10-curve discrete / 2D continuous double-exponential relaxation surface |
| `hippocampal_tau` (`hnn_tau`) | Heterogeneous time constants `tau_m in [tau_min, tau_max]` + `O(1)` multi-anchor + Fisher/MAS |

Any algorithm can additionally enable the orthogonal low-importance capacity-release plugin via:
`--override algorithm.randomize_rate=0.2`

---

## Quick Start

### 1. Single-Method Training
```bash
# CIFAR-100 (R-CIFAR-100) with HNN Power Decay
python scripts/train.py \
  --benchmark configs/benchmarks/cifar100_cil.yaml \
  --algorithm configs/algorithms/hnn_power.yaml

# CIFAR-100 with VO2 2D Continuous Curve + Low-Fisher Reinit (20%)
python scripts/train.py \
  --benchmark configs/benchmarks/cifar100_cil.yaml \
  --algorithm configs/algorithms/ewc_vo2_curve.yaml \
  --override algorithm.randomize_rate=0.2 train.nepochs=30

# PolypGen Multi-Center Domain-IL Segmentation with PraNet + HNN Power (sum)
python scripts/train.py \
  --benchmark configs/benchmarks/polypgen_dil.yaml \
  --algorithm configs/algorithms/hnn_power.yaml \
  --override data.data_root=D:\data\PolypGen2021_MultiCenterData_v3 algorithm.agg=sum algorithm.half_factor=false

# CLEAR-100 Domain-IL (11 buckets x 100 classes, from-scratch ResNet-18) with HNN Power Decay
python scripts/train.py \
  --benchmark configs/benchmarks/clear100_dil.yaml \
  --algorithm configs/algorithms/hnn_power.yaml \
  --override algorithm.amp_fisher=true algorithm.fisher_max_samples=2000
```

### 2. Fair Multi-Method Comparison (Shared Task 0 Checkpoint)
```bash
# Compare all baselines & HNN variants on CIFAR-100 from the exact same Task 0 weights
python scripts/compare.py --suite configs/suites/suite_cifar100.yaml

# Compare all baselines & HNN variants on CLEAR-100 from the exact same Bucket 0 weights
python scripts/compare.py --suite configs/suites/suite_clear100.yaml

# Compare all baselines & HNN variants on PolypGen from the exact same Domain 0 weights
python scripts/compare.py --suite configs/suites/suite_polypgen.yaml \
  --override data.data_root=D:\data\PolypGen2021_MultiCenterData_v3
```

### 3. Full Quantitative Segmentation Evaluation
```bash
python scripts/eval_seg.py \
  --config runs/polypgen/<run_dir>/config.yaml \
  --ckpt_dir runs/polypgen/<run_dir>/checkpoints
```
