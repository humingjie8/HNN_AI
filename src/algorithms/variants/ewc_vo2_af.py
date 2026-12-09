"""Preserved experimental variants from `vo2_sim_snn/approaches/`:
  - `ewc_vo2_af`  : Auxiliary empty-net active-forgetting / anti-interference Fisher term (`ewc_vo2.py`)
  - `ewc_vo2_cpr` : Classifier-Projection / output-entropy regularization (`ewc_vo2_v1.py`)

Both are decoupled from SNN/device code and global `argparse` so they can be
tested, refactored, and compared cleanly on pure PyTorch CNN/segmentation models.
"""

from copy import deepcopy
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.registry import ALGO_REGISTRY

from ..hnn_power import HNNPowerDecayAlgorithm
from ..param_filter import ParameterFilter


@ALGO_REGISTRY.register("ewc_vo2_af")
class EWCVO2AFAlgorithm(HNNPowerDecayAlgorithm):
    """HNN/EWC-VO2 + Auxiliary Empty-Net (AF) dual-penalty variant.

    Preserves the core idea from `vo2_sim_snn/approaches/ewc_vo2.py`:
    maintains a parallel auxiliary network (`model_emp`) trained on the current task
    to estimate current-task parameter importance (`fisher_emp`), and adds an
    optional AF term `0.5 * lamb_af * sum(fisher_emp * (theta - theta_emp)^2)`
    alongside the VO2-decayed historical EWC penalty.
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
        self.lamb_af = float(self.cfg.get("lamb_af", 0.0))
        self.emp_lr = float(self.cfg.get("emp_lr", self.cfg.get("lr", 1e-3)))
        self.model_emp: Optional[nn.Module] = None
        self.optimizer_emp: Optional[torch.optim.Optimizer] = None
        self.fisher_emp: Optional[Dict[str, torch.Tensor]] = None
        self.emp_params: Optional[Dict[str, torch.Tensor]] = None

    def before_task(self, task_id: int) -> None:
        super().before_task(task_id)
        if task_id > 0 and self.lamb_af > 0.0:
            self.model_emp = deepcopy(self.model).to(self.device)
            self.optimizer_emp = torch.optim.Adam(self.model_emp.parameters(), lr=self.emp_lr)
            self.fisher_emp = None
            self.emp_params = None

    def extra_train_step(self, task_id: int, batch, task_adapter) -> None:
        if task_id <= 0 or self.lamb_af <= 0.0 or self.model_emp is None or self.optimizer_emp is None:
            return
        self.model_emp.train()
        self.optimizer_emp.zero_grad(set_to_none=True)
        loss_emp = task_adapter.compute_train_loss(self.model_emp, batch, task_id, self.device)
        loss_emp.float().backward()
        self.optimizer_emp.step()

        # Snapshot detached auxiliary params & instantaneous squared gradients as lightweight AF proxy
        with torch.no_grad():
            self.emp_params = {
                name: p.detach().float().clone()
                for name, p in self.param_filter.iter_managed_parameters(self.model_emp)
            }
            self.fisher_emp = {
                name: (p.grad.detach().float().pow(2) if p.grad is not None else torch.zeros_like(p, dtype=torch.float32))
                for name, p in self.param_filter.iter_managed_parameters(self.model_emp)
            }

    def penalty(self, task_id: int, outputs: Optional[torch.Tensor] = None) -> torch.Tensor:
        base_loss = super().penalty(task_id, outputs=outputs)
        if task_id <= 0 or self.lamb_af <= 0.0 or self.fisher_emp is None or self.emp_params is None:
            return base_loss
        af_loss = self._quadratic_penalty(
            self.fisher_emp,
            self.emp_params,
            weight=self.lamb_af,
            half_factor=True,
        )
        return base_loss + af_loss


@ALGO_REGISTRY.register("ewc_vo2_cpr")
class EWCVO2CPRAlgorithm(HNNPowerDecayAlgorithm):
    """HNN/EWC-VO2 + Classifier-Projection Regularization (output entropy bonus).

    Preserves the CPR regularization term from `vo2_sim_snn/approaches/ewc_vo2_v1.py`:
    encourages wider local minima by penalizing negative prediction entropy (-lamb_cpr * H(p)).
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
        self.lamb_cpr = float(self.cfg.get("lamb_cpr", 0.1))

    def penalty(self, task_id: int, outputs: Optional[torch.Tensor] = None) -> torch.Tensor:
        base_loss = super().penalty(task_id, outputs=outputs)
        if self.lamb_cpr <= 0.0 or outputs is None or not torch.is_tensor(outputs):
            return base_loss
        if outputs.dim() == 2 and outputs.size(1) > 1:
            probs = F.softmax(outputs.float(), dim=1)
            log_probs = F.log_softmax(outputs.float(), dim=1)
            entropy = -(probs * log_probs).sum(dim=1).mean()
            return base_loss - self.lamb_cpr * entropy
        return base_loss
