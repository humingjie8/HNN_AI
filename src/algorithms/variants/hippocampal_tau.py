"""Hippocampus-inspired heterogeneous-timescale consolidator with O(1) multi-anchor aggregation.

Preserved from the original `E:\\HNN_AI\\continual\\hippocampal.py` and wrapped into
the unified `BaseCLAlgorithm` lifecycle so it can be directly compared alongside
`hnn_power`, `hnn_rank`, `ewc_vo2_curve`, and baselines on both CIFAR-100 and PolypGen.
"""

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from src.utils.registry import ALGO_REGISTRY

from ..base import BaseCLAlgorithm
from ..param_filter import ParameterFilter


@ALGO_REGISTRY.register("hippocampal_tau", "hnn_tau")
class HippocampalTauAlgorithm(BaseCLAlgorithm):
    """Parameter-wise heterogeneous time constants tau_m in [tau_min, tau_max] with O(1) multi-anchor cache."""

    def __init__(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        device: torch.device,
        param_filter: Optional[ParameterFilter] = None,
        save_dir: str = "",
    ):
        super().__init__(model, cfg, device, param_filter, save_dir)
        self.mode = str(self.cfg.get("tau_mode", "HNN"))  # 'HNN', 'EWC', 'Online-EWC', 'BP'
        self.lambda_cl = float(self.cfg.get("lambda_cl", self.cfg.get("lamb", 1e5)))
        self.eps = float(self.cfg.get("eps", 1e-8))
        self.tau_min = max(float(self.cfg.get("tau_min", 0.5)), self.eps)
        self.tau_max = max(float(self.cfg.get("tau_max", 20.0)), self.tau_min)
        self.tau_uniform = float(self.cfg.get("tau_uniform", 2.0))
        self.tau_gamma = max(float(self.cfg.get("tau_gamma", 2.0)), self.eps)
        self.continuous_decay = bool(self.cfg.get("continuous_decay", True))
        self.reconsolidation_eta = float(self.cfg.get("reconsolidation_eta", 0.0))
        self.anchor_mode = str(self.cfg.get("anchor_mode", "multi"))  # 'multi' or 'last'
        self.norm_importance = str(self.cfg.get("norm_importance", "none"))  # 'none', 'layer', 'mean'

        self.task_memories: List[Dict[str, Any]] = []
        self._active_stiffness: Dict[str, torch.Tensor] = {}
        self._active_anchor: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _active_mask(flat_imp: torch.Tensor, rel_eps: float = 1e-12) -> torch.Tensor:
        if flat_imp.numel() == 0:
            return torch.zeros_like(flat_imp, dtype=torch.bool)
        max_val = float(flat_imp.max().item())
        if max_val <= 0.0:
            return torch.zeros_like(flat_imp, dtype=torch.bool)
        return flat_imp > (rel_eps * max_val)

    def _compute_quantile_score(self, imp: torch.Tensor) -> torch.Tensor:
        flat = imp.clamp_min(0.0).reshape(-1)
        n = flat.numel()
        if n <= 1:
            return torch.zeros_like(imp)

        active_idx = torch.nonzero(self._active_mask(flat), as_tuple=False).squeeze(1)
        m = active_idx.numel()
        ranks = torch.zeros(n, dtype=imp.dtype, device=imp.device)
        if m == 1:
            ranks[active_idx] = 1.0
        elif m > 1:
            order = torch.argsort(flat[active_idx])
            ranks[active_idx[order]] = torch.linspace(
                0.0, 1.0, steps=m, dtype=imp.dtype, device=imp.device
            )
        return ranks.view_as(imp)

    def _map_to_time_constants(self, imp: torch.Tensor) -> Optional[torch.Tensor]:
        if self.mode == "EWC":
            return None
        if self.mode == "Online-EWC":
            return torch.full_like(imp, self.tau_uniform)
        if self.mode == "HNN":
            rank = self._compute_quantile_score(imp)
            log_ratio = math.log(self.tau_max / self.tau_min)
            return self.tau_min * torch.exp(log_ratio * rank.pow(self.tau_gamma))
        return None

    def _normalize_importance_dict(self, raw_imp: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.norm_importance == "none":
            return {k: v.detach().cpu().float().clone() for k, v in raw_imp.items()}
        if self.norm_importance == "layer":
            return {
                k: (v.detach().cpu().float() / (v.detach().cpu().float().mean() + self.eps))
                for k, v in raw_imp.items()
            }
        if self.norm_importance == "mean":
            kept = [v.detach().cpu().float() for v in raw_imp.values()]
            total_sum = sum(t.sum().item() for t in kept)
            total_num = sum(t.numel() for t in kept)
            global_mean = (total_sum / max(total_num, 1)) + self.eps
            return {k: v.detach().cpu().float() / global_mean for k, v in raw_imp.items()}
        raise ValueError(f"Unsupported norm_importance: {self.norm_importance}")

    def before_epoch(self, task_id: int, epoch: int, total_epochs: int) -> None:
        self._prepare_epoch(current_task_id=task_id, epoch=epoch, total_epochs=total_epochs)

    def _prepare_epoch(self, current_task_id: int, epoch: int, total_epochs: int) -> None:
        if self.mode == "BP" or not self.task_memories:
            self._active_stiffness.clear()
            self._active_anchor.clear()
            self.active_importance = None
            return

        if self.continuous_decay:
            progress = float(epoch) / float(max(total_epochs, 1))
            t_now = float(current_task_id - 1) + progress
        else:
            t_now = float(current_task_id - 1)

        latest_theta = self.task_memories[-1]["theta"]
        param_names = list(latest_theta.keys())

        new_stiffness: Dict[str, torch.Tensor] = {}
        new_anchor: Dict[str, torch.Tensor] = {}

        for name in param_names:
            stiff_acc = torch.zeros_like(latest_theta[name])
            weighted_theta_acc = torch.zeros_like(latest_theta[name])

            for mem in self.task_memories:
                if name not in mem["importance"]:
                    continue
                imp_k = mem["importance"][name]
                tau_k = mem["tau"][name]
                theta_k = mem["theta"][name]

                dt = max(t_now - float(mem["task_id"]), 0.0)
                if tau_k is None or math.isinf(self.tau_max):
                    retention = 1.0
                else:
                    retention = torch.exp(-dt / tau_k.clamp_min(self.eps))

                eff_imp = imp_k * retention
                stiff_acc += eff_imp
                if self.anchor_mode == "multi":
                    weighted_theta_acc += eff_imp * theta_k

            if self.anchor_mode == "multi":
                anchor = torch.where(
                    stiff_acc > self.eps,
                    weighted_theta_acc / (stiff_acc + self.eps),
                    latest_theta[name],
                )
            else:
                anchor = latest_theta[name]

            new_stiffness[name] = stiff_acc.to(self.device, non_blocking=True)
            new_anchor[name] = anchor.to(self.device, non_blocking=True)

        self._active_stiffness = new_stiffness
        self._active_anchor = new_anchor
        self.active_importance = self._active_stiffness
        self.old_params = self._active_anchor

    def penalty(self, task_id: int, outputs: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.mode == "BP" or task_id <= 0 or not self._active_stiffness or self.lambda_cl <= 0.0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        return self._quadratic_penalty(
            self._active_stiffness,
            self._active_anchor,
            weight=self.lambda_cl,
            half_factor=True,
        )

    def after_task(self, task_id: int, data_loader, task_adapter) -> None:
        if self.mode == "BP":
            return

        raw_imp = self.estimate_task_importance(task_id, data_loader, task_adapter)
        norm_imp = self._normalize_importance_dict(raw_imp)

        theta_snapshot: Dict[str, torch.Tensor] = {}
        imp_snapshot: Dict[str, torch.Tensor] = {}
        tau_snapshot: Dict[str, Optional[torch.Tensor]] = {}
        current_scores: Dict[str, torch.Tensor] = {}

        for name, param in self.param_filter.iter_managed_parameters(self.model):
            if name not in norm_imp:
                continue
            imp_cpu = norm_imp[name]
            theta_snapshot[name] = param.detach().cpu().float().clone()
            imp_snapshot[name] = imp_cpu
            tau_snapshot[name] = self._map_to_time_constants(imp_cpu)
            if self.mode == "HNN" and self.reconsolidation_eta > 0.0:
                current_scores[name] = self._compute_quantile_score(imp_cpu)

        if self.mode == "HNN" and self.reconsolidation_eta > 0.0 and self.task_memories:
            for prev_mem in self.task_memories:
                for name, prev_tau in prev_mem["tau"].items():
                    if prev_tau is not None and name in current_scores:
                        boost = 1.0 + self.reconsolidation_eta * current_scores[name]
                        prev_mem["tau"][name] = (prev_tau * boost).clamp_max(self.tau_max)

        self.task_memories.append({
            "task_id": int(task_id),
            "theta": theta_snapshot,
            "importance": imp_snapshot,
            "tau": tau_snapshot,
        })
        self._prepare_epoch(current_task_id=task_id + 1, epoch=0, total_epochs=1)

    def get_diagnostics(self) -> Dict[str, float]:
        if not self.task_memories:
            return {}
        latest = self.task_memories[-1]
        latest_tau = latest["tau"]
        latest_imp = latest["importance"]

        total_params = 0
        active_params = 0
        for imp in latest_imp.values():
            flat_imp = imp.clamp_min(0.0).reshape(-1)
            total_params += flat_imp.numel()
            active_params += int(self._active_mask(flat_imp).sum().item())
        active_ratio = float(active_params) / float(max(total_params, 1))

        tau_tensors = []
        weighted_tau_sum = 0.0
        total_imp_sum = 0.0
        for name, tau in latest_tau.items():
            if tau is None:
                continue
            flat_tau = tau.reshape(-1)
            tau_tensors.append(flat_tau)
            if name in latest_imp:
                flat_imp = latest_imp[name].clamp_min(0.0).reshape(-1)
                weighted_tau_sum += float((flat_imp * flat_tau).sum().item())
                total_imp_sum += float(flat_imp.sum().item())

        if not tau_tensors:
            return {"tau_mean": float("inf"), "tau_eff": float("inf"), "active_ratio": active_ratio}

        all_tau = torch.cat(tau_tensors)
        tau_mean = float(all_tau.mean().item())
        tau_eff = (weighted_tau_sum / total_imp_sum) if total_imp_sum > 0.0 else tau_mean
        return {
            "tau_mean": tau_mean,
            "tau_std": float(all_tau.std(unbiased=False).item()),
            "tau_eff": float(tau_eff),
            "active_ratio": active_ratio,
        }
