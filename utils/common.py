import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preference: str = 'auto') -> torch.device:
    if preference == 'cuda':
        return torch.device('cuda')
    if preference == 'mps':
        return torch.device('mps')
    if preference == 'cpu':
        return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def clip_gradient(optimizer: torch.optim.Optimizer, grad_clip: float) -> None:
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def adjust_lr(
    optimizer: torch.optim.Optimizer,
    init_lr: float,
    epoch: int,
    decay_rate: float = 0.1,
    decay_epoch: int = 30,
) -> float:
    """Step learning rate decay anchored to `init_lr` (avoids repeated compounding)."""
    decay = decay_rate ** (epoch // decay_epoch)
    lr = init_lr * decay
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


class AvgMeter:
    """Tracks running mean over the most recent `num` scalar values."""

    def __init__(self, num: int = 40):
        self.num = num
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0
        self.losses = []

    def update(self, val, n: int = 1) -> None:
        scalar = float(val.item()) if torch.is_tensor(val) else float(val)
        self.val = scalar
        self.sum += scalar * n
        self.count += n
        self.avg = self.sum / self.count
        self.losses.append(scalar)

    def show(self) -> float:
        if not self.losses:
            return 0.0
        recent = self.losses[max(len(self.losses) - self.num, 0):]
        return float(sum(recent) / len(recent))


def freeze_model(model: torch.nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def compute_cl_metrics(perf_matrix, single_task_scores=None):
    """Compute continual learning metrics (AAC, BWT, FWT) from a T x T performance matrix R."""
    R = np.asarray(perf_matrix, dtype=np.float64)
    T = R.shape[0]
    if T == 0:
        return {'AAC': float('nan'), 'BWT': float('nan'), 'FWT': float('nan')}

    aac = float(np.nanmean(R[T - 1, :]))
    if T > 1:
        bwt = float(np.nanmean([R[T - 1, i] - R[i, i] for i in range(T - 1)]))
        if single_task_scores is not None:
            baseline = np.asarray(single_task_scores, dtype=np.float64)
            fwt = float(np.nanmean([R[i - 1, i] - baseline[i] for i in range(1, T)]))
        else:
            upper = [R[i - 1, i] for i in range(1, T) if not np.isnan(R[i - 1, i])]
            fwt = float(np.mean(upper)) if upper else float('nan')
    else:
        bwt, fwt = 0.0, 0.0

    return {'AAC': aac, 'BWT': bwt, 'FWT': fwt}
