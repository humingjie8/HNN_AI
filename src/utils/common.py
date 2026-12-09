import os
import random
from copy import deepcopy
from typing import Dict, OrderedDict

import numpy as np
import torch
import torch.nn as nn


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def get_model_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Return a CPU detached clone of `model.state_dict()`."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def set_model_state(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(deepcopy(state_dict), strict=True)


def save_model_state(model_or_state, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if isinstance(model_or_state, nn.Module):
        state = get_model_state(model_or_state)
    else:
        state = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in model_or_state.items()}
    torch.save(state, path)


def freeze_model(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def compute_weight_differences(
    model_new: nn.Module,
    old_params: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Compute parameter drift `(theta_new - theta_old)` on CPU for analysis."""
    diffs: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in model_new.named_parameters():
            if name in old_params and param.shape == old_params[name].shape:
                diffs[name] = (param.detach().cpu().float() - old_params[name].detach().cpu().float())
    return diffs


class AvgMeter:
    """Running average tracker."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        v = float(val.detach().item()) if torch.is_tensor(val) else float(val)
        self.val = v
        self.sum += v * n
        self.count += n
        if self.count > 0:
            self.avg = self.sum / self.count


def project_root() -> str:
    """Return absolute path to the repository root (`E:\\HNN_AI`)."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
