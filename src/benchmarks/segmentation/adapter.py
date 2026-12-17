from contextlib import nullcontext
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base import TaskAdapter
from .losses import structure_loss
from .metrics import batch_dice_iou


class SegmentationAdapter(TaskAdapter):
    """TaskAdapter for PolypGen Domain-IL medical image segmentation (PraNet / PraNet-CL / PraNet-Elite / UNET).

    Supports:
      - Multi-scale training (`size_rates=[0.75, 1.0, 1.25]` or `[1.0]`)
      - PraNet deep-supervision auxiliary losses with configurable `aux_loss_weight`
      - Optional auxiliary losses during Fisher calculation (`use_aux_fisher`)
      - Unified `mDice` (`main_metric`) and `mIoU` evaluation across domains
    """

    main_metric_name: str = "dice"
    higher_is_better: bool = True

    def __init__(
        self,
        model_name: str = "pranet",
        trainsize: int = 256,
        multiscale: bool = False,
        multiscale_step_per_scale: bool = False,
        aux_loss_weight: float = 1.0,
        aux_loss_weight_after_t0: Optional[float] = None,
        use_aux_fisher: bool = False,
        threshold: float = 0.5,
    ):
        self.model_name = model_name.lower()
        self.trainsize = int(trainsize)
        self.size_rates: Sequence[float] = (0.75, 1.0, 1.25) if multiscale else (1.0,)
        self.multiscale_step_per_scale = bool(multiscale_step_per_scale)
        self.aux_loss_weight = float(aux_loss_weight)
        self.aux_loss_weight_after_t0 = (
            float(aux_loss_weight_after_t0)
            if aux_loss_weight_after_t0 is not None
            else self.aux_loss_weight
        )
        self.use_aux_fisher = bool(use_aux_fisher)
        self.threshold = float(threshold)

    def get_trainable_parameters(self, model: nn.Module, task_id: int) -> List[nn.Parameter]:
        if self.model_name != "pranet_cl":
            return [p for p in model.parameters() if p.requires_grad]
        active_prefix = f"last.{task_id}."
        return [
            param
            for name, param in model.named_parameters()
            if param.requires_grad
            and (not name.startswith("last.") or name.startswith(active_prefix))
        ]

    def _forward_outputs(self, model: nn.Module, images: torch.Tensor, task_id: int):
        outputs = model(images)
        if self.model_name == "unet":
            return outputs, None, None, None
        lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2 = outputs
        head_out = lateral_map_2[task_id] if isinstance(lateral_map_2, (list, tuple)) else lateral_map_2
        return head_out, lateral_map_3, lateral_map_4, lateral_map_5

    def _compute_seg_loss(
        self,
        model: nn.Module,
        images: torch.Tensor,
        gts: torch.Tensor,
        task_id: int,
        use_aux: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        head_out, m3, m4, m5 = self._forward_outputs(model, images, task_id)
        gts_f = gts.float()
        loss2 = structure_loss(head_out.float(), gts_f)
        if (not use_aux) or m3 is None:
            return loss2, head_out
        aux_w = self.aux_loss_weight_after_t0 if task_id > 0 else self.aux_loss_weight
        loss3 = structure_loss(m3.float(), gts_f)
        loss4 = structure_loss(m4.float(), gts_f)
        loss5 = structure_loss(m5.float(), gts_f)
        return loss2 + aux_w * (loss3 + loss4 + loss5), head_out

    def forward_and_loss(
        self,
        model: nn.Module,
        batch,
        task_id: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
        images, gts = batch
        images = images.to(device, non_blocking=True)
        gts = gts.to(device, non_blocking=True)

        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        primary_out = None
        dice_val, iou_val = 0.0, 0.0

        for rate in self.size_rates:
            if rate != 1.0:
                sz = int(round(self.trainsize * rate / 32) * 32)
                img_s = F.interpolate(images, size=(sz, sz), mode="bilinear", align_corners=True)
                gt_s = F.interpolate(gts, size=(sz, sz), mode="bilinear", align_corners=True)
            else:
                img_s, gt_s = images, gts

            loss_s, head_out = self._compute_seg_loss(model, img_s, gt_s, task_id, use_aux=True)
            total_loss = total_loss + loss_s
            if rate == 1.0 or primary_out is None:
                primary_out = head_out
                with torch.no_grad():
                    dice_val, iou_val = batch_dice_iou(head_out, gt_s, threshold=self.threshold)

        total_loss = total_loss / float(len(self.size_rates))
        return total_loss, primary_out, {"dice": dice_val, "iou": iou_val}

    def forward_and_loss_single_scale(
        self,
        model: nn.Module,
        batch,
        task_id: int,
        device: torch.device,
        rate: float = 1.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
        """Forward pass and segmentation loss for a single multi-scale resize rate."""
        images, gts = batch
        images = images.to(device, non_blocking=True)
        gts = gts.to(device, non_blocking=True)

        if rate != 1.0:
            sz = int(round(self.trainsize * rate / 32) * 32)
            img_s = F.interpolate(images, size=(sz, sz), mode="bilinear", align_corners=True)
            gt_s = F.interpolate(gts, size=(sz, sz), mode="bilinear", align_corners=True)
        else:
            img_s, gt_s = images, gts

        loss_s, head_out = self._compute_seg_loss(model, img_s, gt_s, task_id, use_aux=True)
        if rate == 1.0:
            with torch.no_grad():
                dice_val, iou_val = batch_dice_iou(head_out, gt_s, threshold=self.threshold)
        else:
            dice_val, iou_val = 0.0, 0.0
        return loss_s, head_out, {"dice": dice_val, "iou": iou_val}

    def compute_importance_loss(
        self,
        model: nn.Module,
        batch,
        task_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        images, gts = batch
        images = images.to(device, non_blocking=True)
        gts = gts.to(device, non_blocking=True)
        loss, _ = self._compute_seg_loss(
            model, images, gts, task_id, use_aux=self.use_aux_fisher
        )
        return loss

    def compute_mas_output(
        self,
        model: nn.Module,
        batch,
        task_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        images, _ = batch
        images = images.to(device, non_blocking=True)
        head_out, _, _, _ = self._forward_outputs(model, images, task_id)
        return head_out

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        data_loader,
        task_id: int,
        device: torch.device,
        use_amp: bool = False,
    ) -> Dict[str, float]:
        was_training = model.training
        model.eval()
        loss_sum = 0.0
        dice_sum = 0.0
        iou_sum = 0.0
        total = 0

        autocast_ctx = (
            torch.amp.autocast("cuda", enabled=use_amp)
            if device.type == "cuda"
            else nullcontext()
        )

        for images, gts in data_loader:
            images = images.to(device, non_blocking=True)
            gts = gts.to(device, non_blocking=True)
            bs = images.size(0)
            with autocast_ctx:
                loss, head_out = self._compute_seg_loss(model, images, gts, task_id, use_aux=False)
            dice, iou = batch_dice_iou(head_out, gts, threshold=self.threshold)
            loss_sum += float(loss.item()) * bs
            dice_sum += dice * bs
            iou_sum += iou * bs
            total += bs

        model.train(was_training)
        if total == 0:
            return {"loss": 0.0, "dice": 0.0, "iou": 0.0, "main_metric": 0.0}
        mdice = dice_sum / float(total)
        miou = iou_sum / float(total)
        return {
            "loss": loss_sum / float(total),
            "dice": mdice,
            "iou": miou,
            "main_metric": mdice,
        }
