import argparse


def _add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        '--dataset',
        type=str,
        default='polyp',
        choices=['polyp', 'cifar100'],
        help='Benchmark dataset: polyp (multi-center segmentation) or cifar100 (classification)',
    )
    parser.add_argument(
        '--data_root',
        type=str,
        default='./datasets',
        help='Root directory of the dataset (for cifar100 it will auto-download here if missing)',
    )
    parser.add_argument(
        '--model',
        type=str,
        default='auto',
        choices=['auto', 'pranet', 'unet', 'alexnet_cifar', 'resnet18_cifar'],
        help='Model architecture (auto selects pranet for polyp, alexnet_cifar for cifar100)',
    )
    parser.add_argument(
        '--method',
        type=str,
        default='HNN',
        choices=['BP', 'EWC', 'Online-EWC', 'HNN'],
        help='Continual learning method: BP, EWC, Online-EWC, or HNN (heterogeneous tau)',
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'mps', 'cpu'],
        help='Device to run on (auto selects cuda > mps > cpu)',
    )
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    return parser


def resolve_train_defaults(opt: argparse.Namespace) -> argparse.Namespace:
    """Fill dataset-aware defaults when user leaves model/lr/batchsize/epoch unspecified."""
    if opt.model == 'auto':
        opt.model = 'pranet' if opt.dataset == 'polyp' else 'alexnet_cifar'

    if opt.dataset == 'cifar100':
        if opt.epoch is None:
            opt.epoch = 20
        if opt.batchsize is None:
            opt.batchsize = 64
        if opt.lr is None:
            opt.lr = 1e-3
        if opt.exp_name is None:
            opt.exp_name = f'CIFAR100_{opt.cifar_split}_{opt.model}'
    else:
        if opt.epoch is None:
            opt.epoch = 40
        if opt.batchsize is None:
            opt.batchsize = 8
        if opt.lr is None:
            opt.lr = 1e-4
        if opt.exp_name is None:
            opt.exp_name = 'PraNet_Res2Net' if opt.model == 'pranet' else opt.model

    return opt


def get_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Unified Continual Learning Training (HNN)')
    _add_common_args(parser)

    # Dataset-specific options
    parser.add_argument(
        '--cifar_split',
        type=str,
        default='random',
        choices=['random', 'superclass'],
        help='CIFAR-100 split: random (R-CIFAR-100) or superclass (S-CIFAR-100)',
    )
    parser.add_argument('--task_num', type=int, default=20, help='Number of tasks (used for cifar100)')
    parser.add_argument('--no_download', action='store_true', help='Disable auto-download for torchvision datasets')
    parser.add_argument('--trainsize', type=int, default=256, help='Input image size (polyp segmentation)')
    parser.add_argument('--train_ratio', type=float, default=0.8, help='Train split ratio (polyp)')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='Validation split ratio (polyp)')

    # Optimization & training schedule (None -> dataset-aware default)
    parser.add_argument('--epoch', type=int, default=None, help='Epochs per task (default: 40 polyp / 20 cifar100)')
    parser.add_argument('--lr', type=float, default=None, help='Initial LR (default: 1e-4 polyp / 1e-3 cifar100)')
    parser.add_argument('--batchsize', type=int, default=None, help='Batch size (default: 8 polyp / 64 cifar100)')
    parser.add_argument('--clip', type=float, default=0.5, help='Gradient clipping value (<=0 disables)')
    parser.add_argument('--decay_rate', type=float, default=0.1, help='LR decay factor')
    parser.add_argument('--decay_epoch', type=int, default=50, help='LR decay step (epochs)')
    parser.add_argument('--shuffle_train', action='store_true', default=True, help='Shuffle training batches')
    parser.add_argument('--save_root', type=str, default='snapshots', help='Root directory for experiment outputs')
    parser.add_argument('--exp_name', type=str, default=None, help='Experiment subdirectory name')
    parser.add_argument('--save_ckpt', action='store_true', default=True, help='Save model checkpoints')
    parser.add_argument('--save_importance', action='store_true', help='Save importance and tau history to disk')

    # Continual learning & HNN hyperparameters
    parser.add_argument(
        '--importance',
        type=str,
        default='fisher',
        choices=['fisher', 'mas'],
        help='Plug-and-play parameter importance estimator',
    )
    parser.add_argument('--lambda_cl', type=float, default=1e5, help='Regularization strength (lambda_SP)')
    parser.add_argument('--tau_min', type=float, default=0.5, help='Minimum time constant for fast-forgetting params')
    parser.add_argument('--tau_max', type=float, default=20.0, help='Maximum time constant for slow-forgetting params')
    parser.add_argument(
        '--tau_uniform',
        type=float,
        default=2.0,
        help='Uniform time constant used by Online-EWC (decay = exp(-dt / tau_uniform))',
    )
    parser.add_argument(
        '--tau_gamma',
        type=float,
        default=2.0,
        help='Power exponent shaping quantile-to-log-tau spectrum (higher = sparser long-memory core)',
    )
    parser.add_argument(
        '--anchor_mode',
        type=str,
        default='multi',
        choices=['multi', 'single'],
        help='multi: O(1) exact multi-task anchor; single: anchor only to previous task',
    )
    parser.add_argument(
        '--no_continuous_decay',
        action='store_true',
        help='Disable intra-task continuous time decay (use discrete integer task age only)',
    )
    parser.add_argument(
        '--reconsolidation_eta',
        type=float,
        default=0.0,
        help='Inter-task reconsolidation strength (>0 extends tau of repeatedly important params)',
    )
    parser.add_argument(
        '--norm_importance',
        type=str,
        default='none',
        choices=['none', 'mean', 'layer'],
        help='Optional normalization applied to importance values used in the penalty',
    )
    parser.add_argument(
        '--protect_shared_ra',
        action='store_true',
        help='Also regularize shared ra3/ra4 layers in PraNet',
    )
    return parser


def get_test_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Continual Learning Inference (Segmentation)')
    _add_common_args(parser)

    parser.add_argument('--testsize', type=int, default=256, help='Inference image size')
    parser.add_argument('--batchsize', type=int, default=32, help='Inference batch size')
    parser.add_argument(
        '--weights_dir',
        type=str,
        required=True,
        help='Directory containing trained checkpoint files (PraNet-t-e.pth)',
    )
    parser.add_argument(
        '--split',
        type=str,
        default='all',
        choices=['all', 'val', 'test'],
        help='Which data split to run inference on (all uses ratio [1.0, 0.0, 0.0])',
    )
    parser.add_argument('--train_ratio', type=float, default=0.8, help='Train split ratio when split != all')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='Val split ratio when split != all')
    return parser


def get_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Continual Learning Evaluation (Segmentation)')
    _add_common_args(parser)

    parser.add_argument(
        '--weights_dir',
        type=str,
        required=True,
        help='Directory containing checkpoints and results/<method>/<ckpt>/<task>/',
    )
    parser.add_argument('--evalsize', type=int, default=256, help='Evaluation image size')
    parser.add_argument(
        '--num_thresholds',
        type=int,
        default=256,
        help='Number of thresholds in [0, 1] for thresholded metrics (Dice/IoU/F/E)',
    )
    parser.add_argument(
        '--eval_future_tasks',
        action='store_true',
        help='Also evaluate checkpoints on tasks beyond their training index (needed for FWT)',
    )
    return parser
