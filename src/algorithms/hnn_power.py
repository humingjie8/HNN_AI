from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.utils.registry import ALGO_REGISTRY

from .base import BaseCLAlgorithm
from .param_filter import ParameterFilter


@ALGO_REGISTRY.register("hnn_power", "hnnv2", "ewc_vo2")
class HNNPowerDecayAlgorithm(BaseCLAlgorithm):
    """Power-law importance-selective Fisher decay (HNNV2 / PraNet EWC-VO2).

    Unifies:
      - `vo2_sim_snn/approaches/HNNV2.py` & `HNN.py` & `ewc_vo2_v2.py`
      - `vo2_sim_kvasir/approaches/hnnv2.py`
      - `Pranet_vo2/mytrain_cl.py` (`compute_decayed_fisher` + `decay_tensor`)

    Stores each task's immutable raw Fisher on CPU (`self.fisher_dict[k]`) and computes:
        F_agg^(t) = scale * sum_{k=0..t} decay_tensor(int(hnn_penalty * (t - k)), F_k)
    where larger importance values decay slower and smaller values decay faster.
    Supports both `agg='mean'` (HNNV2 classification default) and `agg='sum'` (PraNet default).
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
        self.hnn_penalty = float(self.cfg.get("hnn_penalty", 2.0))
        self.decay_method = str(self.cfg.get("decay_method", "linear")).lower()
        self.agg = str(self.cfg.get("agg", "mean")).lower()  # 'mean' or 'sum'
        self.half_factor = bool(self.cfg.get("half_factor", True))
        self.fisher_dict: Dict[int, Dict[str, torch.Tensor]] = {}

    @staticmethod
    def decay_tensor(exponent: int, tensor: torch.Tensor, method: str = "linear") -> torch.Tensor:
        """Non-mutating importance-selective power decay."""
        if exponent <= 0:
            return tensor.clone()

        tensor = torch.nan_to_num(tensor.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if tensor.numel() <= 1:
            return tensor.clone()

        max_val = tensor.max()
        min_val = tensor.min()
        denom = max_val - min_val
        if denom <= 0:
            return torch.zeros_like(tensor) if max_val == 0 else tensor.clone()

        normalized = (tensor - min_val) / (denom + 1e-8)
        if method == "linear":
            weights = normalized
        elif method == "exponential":
            # Map [0, 1] -> [1/e, 1] so high-importance entries stay near 1
            weights = torch.exp(normalized - 1.0)
        else:
            raise ValueError(f"Unsupported decay_method '{method}'. Use 'linear' or 'exponential'.")

        return tensor * (weights ** exponent)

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
            raw_t_cpu = {name: val.detach().float().cpu() for name, val in current.items()}
            self.fisher_dict[task_id] = raw_t_cpu

            if task_id == 0:
                self.active_importance = {
                    name: val.to(self.device) for name, val in raw_t_cpu.items()
                }
            else:
                aggregated = {
                    name: torch.zeros_like(param.data, device=self.device, dtype=torch.float32)
                    for name, param in self.param_filter.iter_managed_parameters(self.model)
                }
                for key, raw_fisher in self.fisher_dict.items():
                    exponent = int(self.hnn_penalty * (task_id - key))
                    for name, agg_tensor in aggregated.items():
                        if name not in raw_fisher:
                            continue
                        decayed = self.decay_tensor(
                            exponent=exponent,
                            tensor=raw_fisher[name].to(self.device, non_blocking=True),
                            method=self.decay_method,
                        )
                        agg_tensor.add_(decayed)

                if self.agg == "mean":
                    denom = float(len(self.fisher_dict))
                    for name in aggregated:
                        aggregated[name].div_(denom)
                self.active_importance = aggregated

            self.old_params = self.snapshot_params()
