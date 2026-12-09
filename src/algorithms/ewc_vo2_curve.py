"""VO2 10-curve / 2D continuous relaxation surface Fisher decay EWC.

Migrated from `vo2_sim_kvasir/approaches/ewc_vo2_curve.py` and generalized to be
completely task- and model-agnostic (usable on both CIFAR-100 and PolypGen).

Supports two importance-to-decay mapping modes (`vo2_mode`):
  - 'continuous' (default): Closed-form 2D analytical surface r(p, dt) fitted to
    the 10 VO2 experimental relaxation curves:
        r(p, dt) = a(p) * exp(-dt / tau1) + (1 - a(p)) * exp(-dt / tau2)
        a(p) = a_min + (a_max - a_min) / (1 + (p / p0)^gamma),  p in [0, 1]
  - 'discrete': Maps each layer's Fisher entries into 10 discrete decile bins
    (0 = lowest 10% / fastest decay, 9 = highest 10% / slowest decay) and looks
    up the 10 individual fitted double-exponential curves r_k(dt).
"""

import json
import math
import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.utils.common import project_root
from src.utils.registry import ALGO_REGISTRY

from .base import BaseCLAlgorithm
from .param_filter import ParameterFilter


DEFAULT_CURVE_PARAMS = [
    {"curve_id": 1, "a": 0.969852, "tau1": 0.348821, "b": 0.030148, "tau2": 5.189338, "c": 0.0},
    {"curve_id": 2, "a": 0.928281, "tau1": 0.348821, "b": 0.071719, "tau2": 19.528479, "c": 0.0},
    {"curve_id": 3, "a": 0.795152, "tau1": 0.348821, "b": 0.204848, "tau2": 23.157106, "c": 0.0},
    {"curve_id": 4, "a": 0.690476, "tau1": 0.348821, "b": 0.309524, "tau2": 15.644181, "c": 0.0},
    {"curve_id": 5, "a": 0.629275, "tau1": 0.348821, "b": 0.370725, "tau2": 14.871799, "c": 0.0},
    {"curve_id": 6, "a": 0.559749, "tau1": 0.348821, "b": 0.440251, "tau2": 18.264368, "c": 0.0},
    {"curve_id": 7, "a": 0.479856, "tau1": 0.348821, "b": 0.520144, "tau2": 16.214898, "c": 0.0},
    {"curve_id": 8, "a": 0.450155, "tau1": 0.348821, "b": 0.549845, "tau2": 16.059143, "c": 0.0},
    {"curve_id": 9, "a": 0.392914, "tau1": 0.348821, "b": 0.607086, "tau2": 15.989580, "c": 0.0},
    {"curve_id": 10, "a": 0.359087, "tau1": 0.348821, "b": 0.640913, "tau2": 17.962367, "c": 0.0},
]

DEFAULT_SURFACE_PARAMS = {
    "tau1": 0.348542,
    "tau2": 16.500463,
    "a_min": 0.012267,
    "a_max": 0.984430,
    "p0": 0.649375,
    "gamma": 1.367208,
}

DEFAULT_CURVE_JSON = os.path.join(project_root(), "assets", "vo2_curves", "vo2_decay_curves_fit.json")


class VO2DecayCurveBank:
    """Evaluates normalized retention for both continuous 2D surface and 10 discrete curves."""

    def __init__(self, curve_path: Optional[str] = None):
        curves, surface = self._load_data(curve_path)
        curves = sorted(curves, key=lambda item: item["curve_id"])
        self.num_levels = len(curves)
        if self.num_levels != 10:
            raise ValueError(f"Expected 10 VO2 decay curves, got {self.num_levels}")

        self.a = torch.tensor([float(c["a"]) for c in curves], dtype=torch.float32)
        self.tau1 = torch.tensor([float(c["tau1"]) for c in curves], dtype=torch.float32)
        self.b = torch.tensor([float(c["b"]) for c in curves], dtype=torch.float32)
        self.tau2 = torch.tensor([float(c["tau2"]) for c in curves], dtype=torch.float32)
        self.c = torch.tensor([float(c.get("c", 0.0)) for c in curves], dtype=torch.float32)

        self.surf_tau1 = float(surface["tau1"])
        self.surf_tau2 = float(surface["tau2"])
        self.surf_a_min = float(surface["a_min"])
        self.surf_a_max = float(surface["a_max"])
        self.surf_p0 = float(surface["p0"])
        self.surf_gamma = float(surface["gamma"])

    @staticmethod
    def _load_data(curve_path: Optional[str]):
        target = curve_path if curve_path else DEFAULT_CURVE_JSON
        if target and os.path.isfile(target):
            with open(target, "r", encoding="utf-8") as f:
                data = json.load(f)
            curves = data.get("curves", DEFAULT_CURVE_PARAMS)
            surface = data.get("continuous_surface", DEFAULT_SURFACE_PARAMS)
            return curves, surface
        return DEFAULT_CURVE_PARAMS, DEFAULT_SURFACE_PARAMS

    def retention(self, elapsed_s: float, device=None, dtype=torch.float32) -> torch.Tensor:
        dt = max(0.0, float(elapsed_s))
        if dt == 0.0:
            return torch.ones(self.num_levels, device=device, dtype=dtype)
        dt_t = torch.tensor(-dt, dtype=torch.float32)
        ret = self.a * torch.exp(dt_t / self.tau1) + self.b * torch.exp(dt_t / self.tau2) + self.c
        return ret.clamp(min=0.0, max=1.0).to(device=device, dtype=dtype)

    def fast_fraction(self, importance_pos: torch.Tensor) -> torch.Tensor:
        p = importance_pos.clamp(0.0, 1.0)
        return self.surf_a_min + (self.surf_a_max - self.surf_a_min) / (
            1.0 + torch.pow(p / self.surf_p0, self.surf_gamma)
        )

    def retention_continuous(self, importance_pos: torch.Tensor, elapsed_s: float) -> torch.Tensor:
        dt = max(0.0, float(elapsed_s))
        if dt == 0.0:
            return torch.ones_like(importance_pos)
        a = self.fast_fraction(importance_pos)
        e1 = math.exp(-dt / self.surf_tau1)
        e2 = math.exp(-dt / self.surf_tau2)
        return (a * e1 + (1.0 - a) * e2).clamp(min=0.0, max=1.0)


def assign_importance_positions(fisher_tensor: torch.Tensor) -> torch.Tensor:
    flat = fisher_tensor.detach().reshape(-1)
    numel = flat.numel()
    if numel == 0:
        return torch.empty_like(fisher_tensor, dtype=torch.float32)
    max_val = flat.max()
    if max_val <= 0:
        return torch.zeros_like(fisher_tensor, dtype=torch.float32)
    if numel == 1 or max_val == flat.min():
        return torch.ones_like(fisher_tensor, dtype=torch.float32)

    _, sorted_indices = torch.sort(flat, descending=False, stable=True)
    ranks = torch.empty(numel, device=flat.device, dtype=torch.float32)
    ranks[sorted_indices] = torch.arange(numel, device=flat.device, dtype=torch.float32)

    pos = ranks / float(numel - 1)
    pos[flat <= 0] = 0.0
    return pos.clamp_(0.0, 1.0).view_as(fisher_tensor)


def assign_importance_bins(fisher_tensor: torch.Tensor, num_levels: int = 10) -> torch.Tensor:
    flat = fisher_tensor.detach().reshape(-1)
    numel = flat.numel()
    if numel == 0:
        return torch.empty_like(fisher_tensor, dtype=torch.uint8)
    max_val = flat.max()
    if max_val <= 0:
        return torch.zeros_like(fisher_tensor, dtype=torch.uint8)
    if numel == 1 or max_val == flat.min():
        return torch.full_like(fisher_tensor, num_levels - 1, dtype=torch.uint8)

    _, sorted_indices = torch.sort(flat, descending=False, stable=True)
    ranks = torch.empty(numel, device=flat.device, dtype=torch.long)
    ranks[sorted_indices] = torch.arange(numel, device=flat.device, dtype=torch.long)

    bins = torch.div(ranks * num_levels, numel, rounding_mode="floor").clamp_(0, num_levels - 1)
    bins[flat <= 0] = 0
    return bins.to(torch.uint8).view_as(fisher_tensor)


@ALGO_REGISTRY.register("ewc_vo2_curve", "vo2_curve")
class EWCVO2CurveAlgorithm(BaseCLAlgorithm):
    """VO2 relaxation-curve / 2D surface Fisher decay EWC."""

    def __init__(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        device: torch.device,
        param_filter: Optional[ParameterFilter] = None,
        save_dir: str = "",
    ):
        super().__init__(model, cfg, device, param_filter, save_dir)
        self.lamb = float(self.cfg.get("lamb", self.cfg.get("lamb_vo2", 1e4)))
        self.vo2_dt = float(self.cfg.get("vo2_dt", 1.0))
        self.vo2_agg = str(self.cfg.get("vo2_agg", "sum")).lower()
        self.vo2_mode = str(self.cfg.get("vo2_mode", "continuous")).lower()
        self.half_factor = bool(self.cfg.get("half_factor", True))
        if self.vo2_mode not in ("continuous", "discrete"):
            raise ValueError(f"Unsupported vo2_mode: {self.vo2_mode}")

        curve_path = self.cfg.get("vo2_curve_path", "")
        self.curve_bank = VO2DecayCurveBank(curve_path=curve_path if curve_path else None)

        self.task_fishers: Dict[int, Dict[str, torch.Tensor]] = {}
        self.task_positions: Dict[int, Dict[str, torch.Tensor]] = {}
        self.task_bins: Dict[int, Dict[str, torch.Tensor]] = {}

    def build_decayed_fisher(self, target_task_id: int) -> Dict[str, torch.Tensor]:
        aggregated = {
            name: torch.zeros_like(param.data, device=self.device, dtype=torch.float32)
            for name, param in self.param_filter.iter_managed_parameters(self.model)
        }
        task_ids = sorted(m for m in self.task_fishers.keys() if m < target_task_id)
        if not task_ids:
            return aggregated

        with torch.no_grad():
            for m in task_ids:
                elapsed_s = (target_task_id - m) * self.vo2_dt
                raw_fisher = self.task_fishers[m]

                if self.vo2_mode == "continuous":
                    pos_m = self.task_positions[m]
                    for name, agg_tensor in aggregated.items():
                        if name not in raw_fisher:
                            continue
                        p_tensor = pos_m[name].to(device=self.device, dtype=torch.float32, non_blocking=True)
                        decay_mask = self.curve_bank.retention_continuous(p_tensor, elapsed_s)
                        agg_tensor.add_(raw_fisher[name].to(self.device, non_blocking=True) * decay_mask)
                else:
                    bins_m = self.task_bins[m]
                    ret_vec = self.curve_bank.retention(elapsed_s, device=self.device, dtype=torch.float32)
                    for name, agg_tensor in aggregated.items():
                        if name not in raw_fisher:
                            continue
                        idx = bins_m[name].to(device=self.device, dtype=torch.long, non_blocking=True)
                        decay_mask = ret_vec[idx]
                        agg_tensor.add_(raw_fisher[name].to(self.device, non_blocking=True) * decay_mask)

            if self.vo2_agg == "mean":
                scale = float(len(task_ids))
                for name in aggregated:
                    aggregated[name].div_(scale)

        return aggregated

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
            raw_copy: Dict[str, torch.Tensor] = {}
            pos_copy: Dict[str, torch.Tensor] = {}
            bins_copy: Dict[str, torch.Tensor] = {}

            for name, value in current.items():
                val_gpu = value.detach().float()
                raw_copy[name] = val_gpu.cpu()
                if self.vo2_mode == "continuous":
                    pos_copy[name] = assign_importance_positions(val_gpu).cpu()
                else:
                    bins_copy[name] = assign_importance_bins(
                        val_gpu, num_levels=self.curve_bank.num_levels
                    ).cpu()

            self.task_fishers[task_id] = raw_copy
            if self.vo2_mode == "continuous":
                self.task_positions[task_id] = pos_copy
            else:
                self.task_bins[task_id] = bins_copy

            self.old_params = self.snapshot_params()
            self.active_importance = self.build_decayed_fisher(target_task_id=task_id + 1)
