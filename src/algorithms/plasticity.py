from typing import Dict, Optional

import torch
import torch.nn as nn


def randomize_smallest_fisher_params(
    model: nn.Module,
    importance_dict: Dict[str, torch.Tensor],
    rate: float = 0.2,
    min_per_layer: int = 1,
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> int:
    """Layer-wise re-initialization of the smallest `rate` fraction of importance elements.

    Unified from `vo2_sim_snn/approaches/ewc_cnn.py` (`randomize_smallest_fisher_params_v2`)
    and `Pranet_vo2/mytrain_cl.py` (`randomize_smallest_fisher_params`).
    Can be attached to ANY continual learning algorithm as an orthogonal plasticity hook.
    """
    if not importance_dict or rate <= 0.0:
        return 0
    if rate >= 1.0:
        raise ValueError(f"Invalid randomization rate={rate}; must be in [0, 1).")

    total_randomized = 0
    param_dict = dict(model.named_parameters())

    with torch.no_grad():
        for name, fisher in importance_dict.items():
            if fisher is None or fisher.numel() == 0 or name not in param_dict:
                continue
            param = param_dict[name]
            if not param.requires_grad or fisher.shape != param.shape:
                continue

            comp_device = torch.device(device) if device is not None else param.device
            fisher_comp = fisher.detach().to(comp_device, dtype=torch.float32)

            flat = fisher_comp.reshape(-1)
            valid_mask = ~(torch.isnan(flat) | torch.isinf(flat))
            n_valid = int(valid_mask.sum().item())
            if n_valid == 0:
                continue

            k = min(max(int(min_per_layer), int(n_valid * rate)), n_valid)
            valid_vals = flat[valid_mask]
            order = torch.argsort(valid_vals)
            sel = order[:k]

            valid_positions = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
            sel_positions = valid_positions[sel]

            mask_flat = torch.zeros_like(flat, dtype=torch.bool)
            mask_flat[sel_positions] = True
            mask = mask_flat.view(param.shape).to(param.device)

            num = int(mask.sum().item())
            if num == 0:
                continue

            if "weight" in name and param.dim() >= 2:
                rand_full = torch.empty_like(param)
                nn.init.xavier_uniform_(rand_full)
                param[mask] = rand_full[mask]
            elif "bias" in name:
                param[mask] = 0.0
            else:
                r = torch.empty_like(param[mask])
                nn.init.uniform_(r, -0.1, 0.1)
                param[mask] = r

            total_randomized += num
            if verbose:
                print(f"[Plasticity] Randomized {num} elements in {name}")

    return total_randomized


class LowFisherReinitHook:
    """Orthogonal capacity-release plugin applied before starting each new task (t > 0)."""

    def __init__(self, rate: float = 0.0, min_per_layer: int = 1, verbose: bool = False):
        self.rate = float(rate)
        self.min_per_layer = int(min_per_layer)
        self.verbose = bool(verbose)

    @property
    def enabled(self) -> bool:
        return self.rate > 0.0

    def apply(
        self,
        model: nn.Module,
        importance_dict: Optional[Dict[str, torch.Tensor]],
        task_id: int,
    ) -> int:
        if not self.enabled or task_id <= 0 or not importance_dict:
            return 0
        count = randomize_smallest_fisher_params(
            model=model,
            importance_dict=importance_dict,
            rate=self.rate,
            min_per_layer=self.min_per_layer,
            verbose=self.verbose,
        )
        print(
            f"[Plasticity] Task {task_id}: re-initialized {count} low-importance params "
            f"(rate={self.rate * 100:.1f}%)"
        )
        return count
