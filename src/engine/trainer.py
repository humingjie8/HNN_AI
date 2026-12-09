from contextlib import nullcontext
import os
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from src.algorithms.base import BaseCLAlgorithm
from src.benchmarks.base import TaskAdapter, TaskSplit
from src.utils.common import AvgMeter, get_model_state, save_model_state, set_model_state


class SingleTaskTrainer:
    """Unified, task-agnostic single-task training loop driven by `TaskAdapter` & `BaseCLAlgorithm`."""

    def __init__(self, cfg: Dict[str, Any], device: torch.device):
        self.cfg = cfg or {}
        self.device = device
        self.nepochs = int(self.cfg.get("nepochs", 20))
        self.lr = float(self.cfg.get("lr", 1e-3))
        self.optimizer_name = str(self.cfg.get("optimizer", "adamw")).lower()
        self.weight_decay = float(self.cfg.get("weight_decay", 1e-4))
        self.momentum = float(self.cfg.get("momentum", 0.9))
        self.scheduler_name = str(self.cfg.get("scheduler", "cosine")).lower()
        self.scheduler_factor = float(self.cfg.get("scheduler_factor", 1.0))
        self.step_size = int(self.cfg.get("decay_epoch", 30))
        self.step_gamma = float(self.cfg.get("decay_rate", 0.1))
        self.clipgrad = float(self.cfg.get("clipgrad", 10.0))
        self.use_amp = bool(self.cfg.get("amp", False)) and device.type == "cuda"
        self.select_by = str(self.cfg.get("select_by", "metric")).lower()  # 'metric', 'loss', 'last'
        self.quiet_epochs = bool(self.cfg.get("quiet_epochs", False))
        self.save_every_epoch = bool(self.cfg.get("save_every_epoch", False))

    def _build_optimizer(self, params) -> Tuple[torch.optim.Optimizer, Any]:
        if self.optimizer_name == "adam":
            optimizer = torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)
        elif self.optimizer_name == "sgd":
            optimizer = torch.optim.SGD(
                params, lr=self.lr, momentum=self.momentum, weight_decay=self.weight_decay
            )
        else:
            optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)

        if self.scheduler_name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, self.nepochs), eta_min=self.lr * 0.01
            )
        elif self.scheduler_name == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=max(1, self.step_size), gamma=self.step_gamma
            )
        elif self.scheduler_name == "exp":
            scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=self.scheduler_factor
            )
        else:
            scheduler = None

        return optimizer, scheduler

    def fit_task(
        self,
        model: nn.Module,
        task: TaskSplit,
        adapter: TaskAdapter,
        algorithm: BaseCLAlgorithm,
        save_dir: str = "",
    ) -> List[Dict[str, Any]]:
        """Train `model` on `task` for `self.nepochs`, restoring best checkpoint according to `select_by`."""
        trainable_params = adapter.get_trainable_parameters(model, task.task_id)
        optimizer, scheduler = self._build_optimizer(trainable_params)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        autocast_ctx = (
            torch.amp.autocast("cuda", enabled=self.use_amp)
            if self.device.type == "cuda"
            else nullcontext()
        )

        best_score = -float("inf") if adapter.higher_is_better else float("inf")
        best_loss = float("inf")
        best_state = get_model_state(model)
        history: List[Dict[str, Any]] = []

        for epoch in range(self.nepochs):
            t0 = time.perf_counter()
            algorithm.before_epoch(task.task_id, epoch, self.nepochs)

            model.train()
            task_loss_meter = AvgMeter()
            reg_loss_meter = AvgMeter()
            metric_meter = AvgMeter()

            for batch in task.train_loader:
                bs = adapter.batch_size(batch)
                algorithm.extra_train_step(task.task_id, batch, adapter)

                optimizer.zero_grad(set_to_none=True)
                with autocast_ctx:
                    task_loss, primary_out, step_metrics = adapter.forward_and_loss(
                        model, batch, task.task_id, self.device
                    )

                reg_loss = algorithm.penalty(task.task_id, outputs=primary_out)
                total_loss = task_loss.float() + reg_loss

                scaler.scale(total_loss).backward()
                if self.clipgrad > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.clipgrad)
                scaler.step(optimizer)
                scaler.update()

                task_loss_meter.update(task_loss, bs)
                reg_loss_meter.update(reg_loss, bs)
                if adapter.main_metric_name in step_metrics:
                    metric_meter.update(step_metrics[adapter.main_metric_name], bs)

            t1 = time.perf_counter()
            val_metrics = adapter.evaluate(
                model, task.val_loader, task.task_id, self.device, use_amp=self.use_amp
            )
            t2 = time.perf_counter()

            val_loss = float(val_metrics["loss"])
            val_main = float(val_metrics["main_metric"])

            if self.select_by == "last":
                improved = True
            elif self.select_by == "loss":
                improved = val_loss < best_loss
            else:
                improved = (
                    (val_main > best_score) if adapter.higher_is_better else (val_main < best_score)
                )

            if improved:
                best_score = val_main
                best_loss = val_loss
                best_state = get_model_state(model)

            if self.save_every_epoch and save_dir:
                save_model_state(
                    model,
                    os.path.join(save_dir, "checkpoints", f"task_{task.task_id}_ep_{epoch}.pth"),
                )

            lr_now = float(optimizer.param_groups[0]["lr"])
            record = {
                "task_id": task.task_id,
                "task_name": task.name,
                "epoch": epoch + 1,
                "train_loss": task_loss_meter.avg,
                "reg_loss": reg_loss_meter.avg,
                f"train_{adapter.main_metric_name}": metric_meter.avg,
                "val_loss": val_loss,
                f"val_{adapter.main_metric_name}": val_main,
                "lr": lr_now,
            }
            history.append(record)

            should_log = (
                (not self.quiet_epochs)
                or epoch == 0
                or epoch == self.nepochs - 1
                or (epoch + 1) % 5 == 0
            )
            if should_log:
                star = " *" if improved else ""
                print(
                    f"  [Task {task.task_id} ({task.name}) | Ep {epoch + 1:3d}/{self.nepochs:3d}] "
                    f"time={t1 - t0:4.1f}s/{t2 - t1:3.1f}s | "
                    f"train_loss={task_loss_meter.avg:.4f}, reg={reg_loss_meter.avg:.4f}, "
                    f"train_{adapter.main_metric_name}={metric_meter.avg:.4f} | "
                    f"val_loss={val_loss:.4f}, val_{adapter.main_metric_name}={val_main:.4f} | "
                    f"lr={lr_now:.2e}{star}",
                    flush=True,
                )

            if scheduler is not None:
                scheduler.step()

        set_model_state(model, best_state)
        return history
