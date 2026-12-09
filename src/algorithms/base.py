import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .importance import estimate_importance
from .param_filter import ParameterFilter
from .plasticity import LowFisherReinitHook


class BaseCLAlgorithm:
    """Unified, model- and task-agnostic continual learning algorithm interface.

    Every algorithm in `src/algorithms/` inherits from this class and interacts with
    training strictly through lifecycle hooks rather than owning a training loop:
      1. `before_task(task_id)`                  - e.g., low-Fisher capacity release / reset
      2. `before_epoch(task_id, epoch, epochs)`  - e.g., intra-task continuous decay
      3. `penalty(task_id, **kwargs)`            - FP32 continual learning regularization loss
      4. `after_task(task_id, loader, adapter)`  - estimate importance, decay & consolidate
      5. `compute_importance_only(...)`          - skip-task0 fair-comparison helper
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        device: torch.device,
        param_filter: Optional[ParameterFilter] = None,
        save_dir: str = "",
    ):
        self.model = model
        self.cfg = cfg or {}
        self.device = device
        self.param_filter = param_filter or ParameterFilter(
            ignore_substrings=tuple(self.cfg.get("ignore_substrings", ("last.", "heads.", "resnet.fc"))),
            exclude_bn=bool(self.cfg.get("exclude_bn", False)),
        )
        self.save_dir = save_dir

        self.importance_backend = str(self.cfg.get("importance", "fisher"))
        self.fisher_max_samples = int(self.cfg.get("fisher_max_samples", 0))
        self.use_amp_fisher = bool(self.cfg.get("amp_fisher", False))

        # Orthogonal capacity-release plugin available to every CL algorithm
        self.plasticity = LowFisherReinitHook(
            rate=float(self.cfg.get("randomize_rate", 0.0)),
            min_per_layer=int(self.cfg.get("randomize_min_per_layer", 1)),
            verbose=bool(self.cfg.get("randomize_verbose", False)),
        )

        # Common state exposed for diagnostics, plasticity hook, and saving
        self.active_importance: Optional[Dict[str, torch.Tensor]] = None
        self.old_params: Optional[Dict[str, torch.Tensor]] = None

    def snapshot_params(self) -> Dict[str, torch.Tensor]:
        return {
            name: param.detach().float().clone().to(self.device)
            for name, param in self.param_filter.iter_managed_parameters(self.model)
        }

    def estimate_task_importance(
        self,
        task_id: int,
        data_loader,
        task_adapter,
    ) -> Dict[str, torch.Tensor]:
        return estimate_importance(
            backend=self.importance_backend,
            model=self.model,
            data_loader=data_loader,
            task_adapter=task_adapter,
            task_id=task_id,
            device=self.device,
            param_filter=self.param_filter,
            max_samples=self.fisher_max_samples,
            use_amp=self.use_amp_fisher,
        )

    def before_task(self, task_id: int) -> None:
        """Called once right before training begins on `task_id`."""
        if self.plasticity.enabled and task_id > 0:
            self.plasticity.apply(self.model, self.active_importance, task_id)

    def before_epoch(self, task_id: int, epoch: int, total_epochs: int) -> None:
        """Called at the beginning of each epoch within `task_id`."""
        return

    def extra_train_step(self, task_id: int, batch, task_adapter) -> None:
        """Optional auxiliary update per batch (e.g., empty-net in EWC-VO2-AF)."""
        return

    def penalty(self, task_id: int, outputs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return FP32 regularization loss for the current forward pass."""
        return torch.zeros((), device=self.device, dtype=torch.float32)

    def after_task(self, task_id: int, data_loader, task_adapter) -> None:
        """Called once after finishing `task_id` (and restoring best weights)."""
        return

    def compute_importance_only(self, task_id: int, data_loader, task_adapter) -> None:
        """Consolidate directly from loaded weights without training (shared Task 0 start)."""
        self.after_task(task_id, data_loader, task_adapter)

    def save_importance(self, task_id: int, save_dir: Optional[str] = None) -> Optional[str]:
        target_dir = save_dir or self.save_dir
        if not target_dir or not self.active_importance:
            return None
        os.makedirs(target_dir, exist_ok=True)
        out_path = os.path.join(target_dir, f"{task_id}_fisher.pth")
        torch.save({k: v.detach().cpu() for k, v in self.active_importance.items()}, out_path)
        return out_path

    def get_diagnostics(self) -> Dict[str, float]:
        """Optional per-task diagnostic metrics logged to CSV."""
        return {}

    def _quadratic_penalty(
        self,
        importance_map: Optional[Dict[str, torch.Tensor]],
        anchor_map: Optional[Dict[str, torch.Tensor]],
        weight: float,
        half_factor: bool = True,
    ) -> torch.Tensor:
        if not importance_map or not anchor_map or weight <= 0.0:
            return torch.zeros((), device=self.device, dtype=torch.float32)

        loss_reg = torch.zeros((), device=self.device, dtype=torch.float32)
        for name, param in self.param_filter.iter_managed_parameters(self.model):
            imp = importance_map.get(name)
            anchor = anchor_map.get(name)
            if imp is None or anchor is None or param.shape != imp.shape or param.shape != anchor.shape:
                continue
            imp_f = torch.nan_to_num(imp.to(self.device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
            anc_f = anchor.to(self.device, dtype=torch.float32)
            term = (imp_f * (param.float() - anc_f).pow(2)).sum()
            if torch.isfinite(term):
                loss_reg = loss_reg + term

        coeff = (0.5 * weight) if half_factor else weight
        return coeff * loss_reg
