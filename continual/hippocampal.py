from typing import Dict, Iterable, List, Optional, Tuple
import math
import torch
import torch.nn as nn


class HippocampalConsolidator:
    """Model-agnostic, plug-and-play continual learning consolidator.

    Unifies four paradigms under a single time-constant formulation:
      - BP         : No regularization (lambda_cl = 0)
      - EWC        : Infinite time constants (tau = inf, no decay)
      - Online-EWC : Uniform scalar time constant across all parameters (tau_m = tau_uniform)
      - HNN        : Hippocampus-inspired parameter-wise heterogeneous time constants
                     tau_m in [tau_min, tau_max] mapped from parameter importance,
                     with intra-task continuous decay, optional inter-task reconsolidation,
                     and O(1)-memory exact multi-anchor aggregation.
    """

    def __init__(
        self,
        method: str = 'HNN',
        lambda_cl: float = 1e5,
        tau_min: float = 0.5,
        tau_max: float = 20.0,
        tau_uniform: float = 2.0,
        tau_gamma: float = 2.0,
        continuous_decay: bool = True,
        reconsolidation_eta: float = 0.0,
        anchor_mode: str = 'multi',
        norm_importance: str = 'none',
        ignored_keywords: Optional[Iterable[str]] = None,
        device: Optional[torch.device] = None,
        eps: float = 1e-8,
    ):
        self.method = method
        self.lambda_cl = float(lambda_cl)
        self.eps = float(eps)
        self.tau_min = max(float(tau_min), self.eps)
        self.tau_max = max(float(tau_max), self.tau_min)
        self.tau_uniform = float(tau_uniform)
        self.tau_gamma = max(float(tau_gamma), self.eps)
        self.continuous_decay = bool(continuous_decay)
        self.reconsolidation_eta = float(reconsolidation_eta)
        self.anchor_mode = anchor_mode
        self.norm_importance = norm_importance
        self.ignored_keywords = tuple(ignored_keywords) if ignored_keywords is not None else ()
        self.device = device or torch.device('cpu')

        # Per-task episodic memories kept in CPU RAM to keep GPU memory O(1)
        # Each entry stores: {'task_id': int, 'theta': dict, 'importance': dict, 'tau': dict}
        self.task_memories: List[Dict] = []

        # Active O(1) aggregated spring cache on `self.device` for the current epoch
        # Equivalent penalty: 0.5 * lambda_cl * sum_m A_m * (theta_m - bar_theta_m)^2
        self._active_stiffness: Dict[str, torch.Tensor] = {}
        self._active_anchor: Dict[str, torch.Tensor] = {}

    def _is_ignored(self, param_name: str) -> bool:
        return any(kw in param_name for kw in self.ignored_keywords)

    @staticmethod
    def _active_mask(flat_imp: torch.Tensor, rel_eps: float = 1e-12) -> torch.Tensor:
        """Identify active (non-dead) parameters using a scale-invariant relative threshold."""
        if flat_imp.numel() == 0:
            return torch.zeros_like(flat_imp, dtype=torch.bool)
        max_val = float(flat_imp.max().item())
        if max_val <= 0.0:
            return torch.zeros_like(flat_imp, dtype=torch.bool)
        return flat_imp > (rel_eps * max_val)

    def _compute_quantile_score(self, imp: torch.Tensor) -> torch.Tensor:
        """Map heavy-tailed layer importance to distribution-free quantile ranks in [0, 1].

        Uses a scale-invariant relative threshold to isolate dead/zero weights (pinned to
        rank 0 -> tau_min), then ranks only the active weights uniformly over [0, 1] so the
        heterogeneous tau spectrum stays continuous without an empty mid-range gap.
        """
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
        """Assign each parameter its memory lifetime tau_m according to `self.method`."""
        if self.method == 'EWC':
            # Infinite lifetime (no decay)
            return None
        if self.method == 'Online-EWC':
            # Uniform lifetime shared by all parameters
            return torch.full_like(imp, self.tau_uniform)
        if self.method == 'HNN':
            # Log-space heterogeneous lifetime: tau = tau_min * (tau_max / tau_min)^(r^gamma)
            rank = self._compute_quantile_score(imp)
            log_ratio = math.log(self.tau_max / self.tau_min)
            return self.tau_min * torch.exp(log_ratio * rank.pow(self.tau_gamma))
        return None

    def _normalize_importance_dict(self, raw_imp: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Optionally normalize importance values used in the penalty term."""
        if self.norm_importance == 'none':
            return {k: v.detach().cpu().clone() for k, v in raw_imp.items()}

        if self.norm_importance == 'layer':
            return {
                k: (v.detach().cpu() / (v.detach().cpu().mean() + self.eps))
                for k, v in raw_imp.items()
            }

        if self.norm_importance == 'mean':
            kept = [v.detach().cpu() for k, v in raw_imp.items() if not self._is_ignored(k)]
            total_sum = sum(t.sum().item() for t in kept)
            total_num = sum(t.numel() for t in kept)
            global_mean = (total_sum / max(total_num, 1)) + self.eps
            return {k: v.detach().cpu() / global_mean for k, v in raw_imp.items()}

        raise ValueError(f'Unsupported norm_importance: {self.norm_importance}')

    def after_task(
        self,
        model: nn.Module,
        importance_dict: Dict[str, torch.Tensor],
        task_id: int,
    ) -> None:
        """Record episodic memory (theta*, importance, tau) after finishing `task_id`."""
        if self.method == 'BP':
            return

        norm_imp = self._normalize_importance_dict(importance_dict)

        theta_snapshot: Dict[str, torch.Tensor] = {}
        imp_snapshot: Dict[str, torch.Tensor] = {}
        tau_snapshot: Dict[str, Optional[torch.Tensor]] = {}
        current_scores: Dict[str, torch.Tensor] = {}

        for name, param in model.named_parameters():
            if not param.requires_grad or self._is_ignored(name) or name not in norm_imp:
                continue
            imp_cpu = norm_imp[name]
            theta_snapshot[name] = param.detach().cpu().clone()
            imp_snapshot[name] = imp_cpu
            tau_snapshot[name] = self._map_to_time_constants(imp_cpu)
            if self.method == 'HNN' and self.reconsolidation_eta > 0.0:
                current_scores[name] = self._compute_quantile_score(imp_cpu)

        # Optional inter-task reconsolidation: repeatedly important params gain longer tau
        if self.method == 'HNN' and self.reconsolidation_eta > 0.0 and self.task_memories:
            for prev_mem in self.task_memories:
                for name, prev_tau in prev_mem['tau'].items():
                    if prev_tau is not None and name in current_scores:
                        boost = 1.0 + self.reconsolidation_eta * current_scores[name]
                        prev_mem['tau'][name] = (prev_tau * boost).clamp_max(self.tau_max)

        self.task_memories.append({
            'task_id': int(task_id),
            'theta': theta_snapshot,
            'importance': imp_snapshot,
            'tau': tau_snapshot,
        })

        # Refresh cache at the start of the upcoming task (task_id + 1, progress = 0)
        self.prepare_epoch(current_task_id=task_id + 1, epoch=0, total_epochs=1)

    def prepare_epoch(
        self,
        current_task_id: int,
        epoch: int,
        total_epochs: int,
    ) -> None:
        """Update O(1) aggregated stiffness A_m(t) and anchor bar_theta_m(t) for this epoch.

        When `continuous_decay=True`, time progresses smoothly within the task:
            t_now = (current_task_id - 1) + epoch / max(total_epochs, 1)
        Otherwise, discrete integer task age `current_task_id - 1 - k` is used.
        """
        if self.method == 'BP' or not self.task_memories:
            self._active_stiffness.clear()
            self._active_anchor.clear()
            return

        if self.continuous_decay:
            progress = float(epoch) / float(max(total_epochs, 1))
            t_now = float(current_task_id - 1) + progress
        else:
            t_now = float(current_task_id - 1)

        latest_theta = self.task_memories[-1]['theta']
        param_names = list(latest_theta.keys())

        new_stiffness: Dict[str, torch.Tensor] = {}
        new_anchor: Dict[str, torch.Tensor] = {}

        for name in param_names:
            stiff_acc = torch.zeros_like(latest_theta[name])
            weighted_theta_acc = torch.zeros_like(latest_theta[name])

            for mem in self.task_memories:
                if name not in mem['importance']:
                    continue
                imp_k = mem['importance'][name]
                tau_k = mem['tau'][name]
                theta_k = mem['theta'][name]

                dt = max(t_now - float(mem['task_id']), 0.0)
                if tau_k is None or math.isinf(self.tau_max):
                    retention = 1.0
                else:
                    retention = torch.exp(-dt / tau_k.clamp_min(self.eps))

                eff_imp = imp_k * retention
                stiff_acc += eff_imp
                if self.anchor_mode == 'multi':
                    weighted_theta_acc += eff_imp * theta_k

            if self.anchor_mode == 'multi':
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

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """Compute continual learning regularization loss using O(1) active cache."""
        if self.method == 'BP' or not self._active_stiffness or self.lambda_cl <= 0.0:
            return torch.tensor(0.0, device=self.device)

        total_loss = torch.tensor(0.0, device=self.device)
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self._active_stiffness:
                continue
            stiff = self._active_stiffness[name]
            anchor = self._active_anchor[name]
            term = torch.sum(stiff * (param - anchor).pow(2))
            if torch.isfinite(term):
                total_loss = total_loss + term

        return 0.5 * self.lambda_cl * total_loss

    def get_tau_stats(self) -> Dict[str, float]:
        """Return unweighted and importance-weighted tau summary statistics for the latest task."""
        if not self.task_memories:
            return {}
        latest = self.task_memories[-1]
        latest_tau = latest['tau']
        latest_imp = latest['importance']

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
            return {
                'tau_mean': float('inf'),
                'tau_std': 0.0,
                'tau_eff': float('inf'),
                'active_ratio': active_ratio,
                'tau_min': float('inf'),
                'tau_max': float('inf'),
            }

        all_tau = torch.cat(tau_tensors)
        tau_mean = float(all_tau.mean().item())
        tau_eff = (weighted_tau_sum / total_imp_sum) if total_imp_sum > 0.0 else tau_mean
        return {
            'tau_mean': tau_mean,
            'tau_std': float(all_tau.std(unbiased=False).item()),
            'tau_eff': float(tau_eff),
            'active_ratio': active_ratio,
            'tau_min': float(all_tau.min().item()),
            'tau_max': float(all_tau.max().item()),
        }

    def state_dict(self) -> Dict:
        return {
            'method': self.method,
            'lambda_cl': self.lambda_cl,
            'tau_min': self.tau_min,
            'tau_max': self.tau_max,
            'tau_uniform': self.tau_uniform,
            'tau_gamma': self.tau_gamma,
            'continuous_decay': self.continuous_decay,
            'reconsolidation_eta': self.reconsolidation_eta,
            'anchor_mode': self.anchor_mode,
            'task_memories': self.task_memories,
        }
