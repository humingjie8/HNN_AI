from typing import Callable, Dict
import torch
import torch.nn as nn


def compute_fisher_importance(
    model: nn.Module,
    data_loader,
    loss_fn: Callable[[nn.Module, tuple, int, torch.device], torch.Tensor],
    device: torch.device,
    task_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """Compute diagonal Fisher Information (mean squared gradient) for each parameter.

    Automatically preserves and restores `model.training` state so BatchNorm / Dropout
    behavior is never silently corrupted for subsequent tasks.
    """
    was_training = model.training
    model.eval()

    importance = {
        name: torch.zeros_like(param, device=device)
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    num_batches = 0
    for batch in data_loader:
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch, task_id, device)
        loss.backward()
        num_batches += 1

        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                importance[name] += param.grad.detach().pow(2)

    if num_batches > 0:
        for name in importance:
            importance[name] /= float(num_batches)

    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return importance


def compute_mas_importance(
    model: nn.Module,
    data_loader,
    output_fn: Callable[[nn.Module, tuple, int, torch.device], torch.Tensor],
    device: torch.device,
    task_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """Compute Memory Aware Synapses (MAS) importance via gradient of squared L2 output norm."""
    was_training = model.training
    model.eval()

    importance = {
        name: torch.zeros_like(param, device=device)
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    num_batches = 0
    for batch in data_loader:
        model.zero_grad(set_to_none=True)
        out = output_fn(model, batch, task_id, device)
        l2_norm_sq = out.pow(2).mean()
        l2_norm_sq.backward()
        num_batches += 1

        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                importance[name] += param.grad.detach().abs()

    if num_batches > 0:
        for name in importance:
            importance[name] /= float(num_batches)

    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return importance


def estimate_importance(
    backend: str,
    model: nn.Module,
    data_loader,
    device: torch.device,
    task_id: int,
    loss_fn: Callable = None,
    output_fn: Callable = None,
) -> Dict[str, torch.Tensor]:
    """Plug-and-play dispatcher for parameter importance estimation."""
    key = backend.lower()
    if key == 'fisher':
        if loss_fn is None:
            raise ValueError('loss_fn is required for Fisher importance estimation.')
        return compute_fisher_importance(model, data_loader, loss_fn, device, task_id=task_id)
    if key == 'mas':
        if output_fn is None:
            raise ValueError('output_fn is required for MAS importance estimation.')
        return compute_mas_importance(model, data_loader, output_fn, device, task_id=task_id)
    raise ValueError(f'Unsupported importance backend: {backend}')
