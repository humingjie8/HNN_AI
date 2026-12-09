from contextlib import nullcontext
from typing import Dict, Optional

import torch
import torch.nn as nn

from .param_filter import ParameterFilter


def compute_fisher_importance(
    model: nn.Module,
    data_loader,
    task_adapter,
    task_id: int,
    device: torch.device,
    param_filter: Optional[ParameterFilter] = None,
    max_samples: int = 0,
    use_amp: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute empirical diagonal Fisher E[(dL/dtheta)^2] in FP32.

    Completely task-agnostic: works identically for CIFAR-100 classification and
    PolypGen segmentation by delegating forward/loss to `task_adapter`.
    Preserves and restores `model.training`.
    """
    was_training = model.training
    model.eval()
    pfilter = param_filter or ParameterFilter()

    fisher: Dict[str, torch.Tensor] = {}
    for name, param in pfilter.iter_managed_parameters(model):
        fisher[name] = torch.zeros_like(param.data, device=device, dtype=torch.float32)

    seen_samples = 0
    num_batches = 0
    autocast_ctx = (
        torch.amp.autocast("cuda", enabled=use_amp)
        if device.type == "cuda"
        else nullcontext()
    )

    for batch in data_loader:
        bs = task_adapter.batch_size(batch)
        if max_samples > 0 and seen_samples >= max_samples:
            break

        model.zero_grad(set_to_none=True)
        with autocast_ctx:
            loss = task_adapter.compute_importance_loss(model, batch, task_id, device)
        loss.float().backward()

        with torch.no_grad():
            for name, param in pfilter.iter_managed_parameters(model):
                if param.grad is None:
                    continue
                g = torch.nan_to_num(param.grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
                fisher[name].add_(g.pow(2))

        seen_samples += bs
        num_batches += 1

    if num_batches > 0:
        scale = float(num_batches)
        for name in fisher:
            fisher[name].div_(scale)

    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return fisher


def compute_mas_importance(
    model: nn.Module,
    data_loader,
    task_adapter,
    task_id: int,
    device: torch.device,
    param_filter: Optional[ParameterFilter] = None,
    max_samples: int = 0,
) -> Dict[str, torch.Tensor]:
    """Compute Memory Aware Synapses (MAS) importance via |d(||f(x)||_2^2)/dtheta|."""
    was_training = model.training
    model.eval()
    pfilter = param_filter or ParameterFilter()

    importance: Dict[str, torch.Tensor] = {}
    for name, param in pfilter.iter_managed_parameters(model):
        importance[name] = torch.zeros_like(param.data, device=device, dtype=torch.float32)

    seen_samples = 0
    num_batches = 0

    for batch in data_loader:
        bs = task_adapter.batch_size(batch)
        if max_samples > 0 and seen_samples >= max_samples:
            break

        model.zero_grad(set_to_none=True)
        out = task_adapter.compute_mas_output(model, batch, task_id, device)
        l2_norm_sq = out.float().pow(2).mean()
        l2_norm_sq.backward()

        with torch.no_grad():
            for name, param in pfilter.iter_managed_parameters(model):
                if param.grad is None:
                    continue
                g = torch.nan_to_num(param.grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
                importance[name].add_(g.abs())

        seen_samples += bs
        num_batches += 1

    if num_batches > 0:
        scale = float(num_batches)
        for name in importance:
            importance[name].div_(scale)

    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return importance


def estimate_importance(
    backend: str,
    model: nn.Module,
    data_loader,
    task_adapter,
    task_id: int,
    device: torch.device,
    param_filter: Optional[ParameterFilter] = None,
    max_samples: int = 0,
    use_amp: bool = False,
) -> Dict[str, torch.Tensor]:
    """Unified dispatcher supporting both Fisher and MAS importance estimators."""
    key = backend.lower()
    if key == "fisher":
        return compute_fisher_importance(
            model=model,
            data_loader=data_loader,
            task_adapter=task_adapter,
            task_id=task_id,
            device=device,
            param_filter=param_filter,
            max_samples=max_samples,
            use_amp=use_amp,
        )
    if key == "mas":
        return compute_mas_importance(
            model=model,
            data_loader=data_loader,
            task_adapter=task_adapter,
            task_id=task_id,
            device=device,
            param_filter=param_filter,
            max_samples=max_samples,
        )
    raise ValueError(f"Unsupported importance backend '{backend}'. Choose 'fisher' or 'mas'.")
