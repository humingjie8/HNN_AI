from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass
class TaskSplit:
    """Standardized per-task data bundle returned by every ContinualBenchmark."""

    task_id: int
    name: str
    train_loader: Any
    val_loader: Any
    test_loader: Any
    fisher_loader: Any = None
    num_classes: Optional[int] = None
    meta: Optional[Dict[str, Any]] = None


class TaskAdapter:
    """Bridges task-specific loss/forward/metrics to the task-agnostic Trainer & CL algorithms."""

    main_metric_name: str = "metric"
    higher_is_better: bool = True

    def batch_size(self, batch) -> int:
        x = batch[0]
        return int(x.size(0))

    def get_trainable_parameters(self, model: nn.Module, task_id: int) -> List[nn.Parameter]:
        return [p for p in model.parameters() if p.requires_grad]

    def forward_and_loss(
        self,
        model: nn.Module,
        batch,
        task_id: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
        """Return `(task_loss, primary_outputs_for_penalty, step_metrics)`."""
        raise NotImplementedError

    def compute_train_loss(self, model: nn.Module, batch, task_id: int, device: torch.device) -> torch.Tensor:
        loss, _, _ = self.forward_and_loss(model, batch, task_id, device)
        return loss

    def compute_importance_loss(
        self,
        model: nn.Module,
        batch,
        task_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        return self.compute_train_loss(model, batch, task_id, device)

    def compute_mas_output(
        self,
        model: nn.Module,
        batch,
        task_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        data_loader,
        task_id: int,
        device: torch.device,
        use_amp: bool = False,
    ) -> Dict[str, float]:
        """Return dict containing at least `loss` and `main_metric`."""
        raise NotImplementedError


class ContinualBenchmark:
    """Unified interface for both Class/Task-IL (CIFAR-100) and Domain-IL (PolypGen)."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def build_tasks(self) -> List[TaskSplit]:
        raise NotImplementedError

    def build_model(self, tasks: Sequence[TaskSplit], device: torch.device) -> nn.Module:
        raise NotImplementedError

    def build_adapter(self) -> TaskAdapter:
        raise NotImplementedError

    def default_ignore_substrings(self) -> Tuple[str, ...]:
        return ("last.", "heads.", "resnet.fc")
