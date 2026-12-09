from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..base import TaskAdapter


class ClassificationAdapter(TaskAdapter):
    """TaskAdapter for multi-head or single-head visual classification (CIFAR-100 / Kvasir / ImageNet32)."""

    main_metric_name: str = "acc"
    higher_is_better: bool = True

    def __init__(self, multi_head: bool = True):
        self.multi_head = bool(multi_head)
        self.ce = nn.CrossEntropyLoss()

    def get_trainable_parameters(self, model: nn.Module, task_id: int) -> List[nn.Parameter]:
        if not self.multi_head:
            return [p for p in model.parameters() if p.requires_grad]
        active_prefixes = (f"last.{task_id}.", f"heads.{task_id}.")
        return [
            param
            for name, param in model.named_parameters()
            if param.requires_grad
            and (
                (not name.startswith("last.") and not name.startswith("heads."))
                or any(name.startswith(pref) for pref in active_prefixes)
            )
        ]

    def _forward_logits(self, model: nn.Module, images: torch.Tensor, task_id: int) -> torch.Tensor:
        if self.multi_head:
            return model(images, task_id=task_id)
        out = model(images)
        return out[task_id] if isinstance(out, (list, tuple)) else out

    def forward_and_loss(
        self,
        model: nn.Module,
        batch,
        task_id: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
        images, targets = batch
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).long()
        logits = self._forward_logits(model, images, task_id)
        loss = self.ce(logits, targets)
        with torch.no_grad():
            acc = float((logits.argmax(dim=1) == targets).float().mean().item())
        return loss, logits, {"acc": acc}

    def compute_mas_output(
        self,
        model: nn.Module,
        batch,
        task_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        images, _ = batch
        images = images.to(device, non_blocking=True)
        return self._forward_logits(model, images, task_id)

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        data_loader,
        task_id: int,
        device: torch.device,
        use_amp: bool = False,
    ) -> Dict[str, float]:
        was_training = model.training
        model.eval()
        loss_sum = 0.0
        correct = 0
        total = 0

        autocast_ctx = (
            torch.amp.autocast("cuda", enabled=use_amp)
            if device.type == "cuda"
            else nullcontext()
        )

        for images, targets in data_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).long()
            bs = images.size(0)
            with autocast_ctx:
                logits = self._forward_logits(model, images, task_id)
                loss = self.ce(logits, targets)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            loss_sum += float(loss.item()) * bs
            total += bs

        model.train(was_training)
        if total == 0:
            return {"loss": 0.0, "acc": 0.0, "main_metric": 0.0}
        acc = correct / float(total)
        return {"loss": loss_sum / float(total), "acc": acc, "main_metric": acc}
