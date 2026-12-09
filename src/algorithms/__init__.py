from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.utils.registry import ALGO_REGISTRY

from .base import BaseCLAlgorithm
from .baselines import EWCAlgorithm, FinetuneAlgorithm, OnlineEWCAlgorithm, RandomInitAlgorithm
from .ewc_vo2_curve import EWCVO2CurveAlgorithm, VO2DecayCurveBank
from .hnn_power import HNNPowerDecayAlgorithm
from .hnn_rank import HNNRankDecayAlgorithm
from .importance import compute_fisher_importance, compute_mas_importance, estimate_importance
from .param_filter import ParameterFilter
from .plasticity import LowFisherReinitHook, randomize_smallest_fisher_params
from .variants import EWCVO2AFAlgorithm, EWCVO2CPRAlgorithm, HippocampalTauAlgorithm


def build_algorithm(
    name: str,
    model: nn.Module,
    cfg: Dict[str, Any],
    device: torch.device,
    param_filter: Optional[ParameterFilter] = None,
    save_dir: str = "",
) -> BaseCLAlgorithm:
    """Instantiate any registered continual learning algorithm by name."""
    cls = ALGO_REGISTRY.get(name)
    return cls(
        model=model,
        cfg=cfg,
        device=device,
        param_filter=param_filter,
        save_dir=save_dir,
    )


__all__ = [
    "ALGO_REGISTRY",
    "BaseCLAlgorithm",
    "ParameterFilter",
    "LowFisherReinitHook",
    "randomize_smallest_fisher_params",
    "compute_fisher_importance",
    "compute_mas_importance",
    "estimate_importance",
    "FinetuneAlgorithm",
    "RandomInitAlgorithm",
    "EWCAlgorithm",
    "OnlineEWCAlgorithm",
    "HNNPowerDecayAlgorithm",
    "HNNRankDecayAlgorithm",
    "EWCVO2CurveAlgorithm",
    "VO2DecayCurveBank",
    "EWCVO2AFAlgorithm",
    "EWCVO2CPRAlgorithm",
    "HippocampalTauAlgorithm",
    "build_algorithm",
]
