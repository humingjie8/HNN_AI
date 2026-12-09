from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.utils.registry import ALGO_REGISTRY

from .base import BaseCLAlgorithm
from .param_filter import ParameterFilter


@ALGO_REGISTRY.register("finetune", "bp")
class FinetuneAlgorithm(BaseCLAlgorithm):
    """Sequential fine-tuning / plain BP baseline (no continual learning regularization)."""

    def after_task(self, task_id: int, data_loader, task_adapter) -> None:
        self.old_params = self.snapshot_params()


@ALGO_REGISTRY.register("random_init")
class RandomInitAlgorithm(BaseCLAlgorithm):
    """Re-initializes managed backbone weights before each new task (lower-bound baseline)."""

    @staticmethod
    def _reset_module_weights(module: nn.Module) -> None:
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()

    def before_task(self, task_id: int) -> None:
        if task_id <= 0:
            return
        with torch.no_grad():
            for name, param in self.param_filter.iter_managed_parameters(self.model):
                if "weight" in name and param.dim() >= 2:
                    nn.init.kaiming_normal_(param, mode="fan_out", nonlinearity="relu")
                elif "bias" in name:
                    nn.init.zeros_(param)
                elif "weight" in name and param.dim() == 1:
                    nn.init.ones_(param)
                else:
                    nn.init.uniform_(param, -0.05, 0.05)


@ALGO_REGISTRY.register("ewc")
class EWCAlgorithm(BaseCLAlgorithm):
    """Standard Elastic Weight Consolidation supporting both `sum` and `mean` Fisher aggregation."""

    def __init__(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        device: torch.device,
        param_filter: Optional[ParameterFilter] = None,
        save_dir: str = "",
    ):
        super().__init__(model, cfg, device, param_filter, save_dir)
        self.lamb = float(self.cfg.get("lamb", 1e4))
        self.agg = str(self.cfg.get("agg", "sum")).lower()  # 'sum' or 'mean'
        self.half_factor = bool(self.cfg.get("half_factor", True))

    def penalty(self, task_id: int, outputs: Optional[torch.Tensor] = None) -> torch.Tensor:
        if task_id <= 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        return self._quadratic_penalty(
            self.active_importance,
            self.old_params,
            weight=self.lamb,
            half_factor=self.half_factor,
        )

    def after_task(self, task_id: int, data_loader, task_adapter) -> None:
        current = self.estimate_task_importance(task_id, data_loader, task_adapter)
        with torch.no_grad():
            if self.active_importance is None or task_id == 0:
                self.active_importance = {k: v.detach().float().clone() for k, v in current.items()}
            elif self.agg == "mean":
                for name, val in current.items():
                    self.active_importance[name] = (
                        val + self.active_importance[name] * float(task_id)
                    ) / float(task_id + 1)
            else:
                for name, val in current.items():
                    self.active_importance[name].add_(val)

            self.old_params = self.snapshot_params()


@ALGO_REGISTRY.register("online_ewc")
class OnlineEWCAlgorithm(EWCAlgorithm):
    """Online EWC with uniform exponential decay: F <- gamma * F_old + F_new."""

    def __init__(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        device: torch.device,
        param_filter: Optional[ParameterFilter] = None,
        save_dir: str = "",
    ):
        super().__init__(model, cfg, device, param_filter, save_dir)
        self.gamma = float(self.cfg.get("online_ewc_gamma", self.cfg.get("gamma", 0.9)))

    def after_task(self, task_id: int, data_loader, task_adapter) -> None:
        current = self.estimate_task_importance(task_id, data_loader, task_adapter)
        with torch.no_grad():
            if self.active_importance is None or task_id == 0:
                self.active_importance = {k: v.detach().float().clone() for k, v in current.items()}
            else:
                for name, val in current.items():
                    self.active_importance[name].mul_(self.gamma).add_(val)
            self.old_params = self.snapshot_params()
