from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.utils.registry import ALGO_REGISTRY

from .base import BaseCLAlgorithm
from .param_filter import ParameterFilter


@ALGO_REGISTRY.register("hnn_rank", "hnn")
class HNNRankDecayAlgorithm(BaseCLAlgorithm):
    """Rank-based linear Fisher decay VO2-EWC (migrated from `vo2_sim_kvasir/approaches/hnn.py`).

    Higher-importance Fisher entries decay slower (near `decay_upper`), while
    lower-importance entries decay faster (near `decay_floor`).
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        device: torch.device,
        param_filter: Optional[ParameterFilter] = None,
        save_dir: str = "",
    ):
        super().__init__(model, cfg, device, param_filter, save_dir)
        self.lamb_vo2 = float(self.cfg.get("lamb_vo2", self.cfg.get("lamb", 1e5)))
        self.decay_upper = float(self.cfg.get("decay_upper", 0.9))
        self.decay_floor = float(self.cfg.get("decay_floor", 0.5))
        self.half_factor = bool(self.cfg.get("half_factor", True))

    def _rank_linear_decay(self, tensor: torch.Tensor) -> torch.Tensor:
        flat = tensor.reshape(-1)
        numel = flat.numel()
        if numel <= 1:
            return tensor * self.decay_upper

        _, sorted_indices = torch.sort(flat, descending=True, stable=True)
        ranks = torch.empty(numel, device=flat.device, dtype=torch.float32)
        ranks[sorted_indices] = torch.arange(numel, device=flat.device, dtype=torch.float32)

        norm_ranks = ranks / float(numel - 1)
        decay_factors = self.decay_upper + (self.decay_floor - self.decay_upper) * norm_ranks
        return (flat * decay_factors).view_as(tensor)

    def penalty(self, task_id: int, outputs: Optional[torch.Tensor] = None) -> torch.Tensor:
        if task_id <= 0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        return self._quadratic_penalty(
            self.active_importance,
            self.old_params,
            weight=self.lamb_vo2,
            half_factor=self.half_factor,
        )

    def after_task(self, task_id: int, data_loader, task_adapter) -> None:
        current = self.estimate_task_importance(task_id, data_loader, task_adapter)
        with torch.no_grad():
            if self.active_importance is None or task_id == 0:
                self.active_importance = {k: v.detach().float().clone() for k, v in current.items()}
            else:
                for name, val in current.items():
                    decayed_old = self._rank_linear_decay(self.active_importance[name])
                    self.active_importance[name] = (val + decayed_old * float(task_id)) / float(
                        task_id + 1
                    )
            self.old_params = self.snapshot_params()
