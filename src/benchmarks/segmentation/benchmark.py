from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from src.utils.registry import BENCHMARK_REGISTRY

from ..base import ContinualBenchmark, TaskAdapter, TaskSplit
from .adapter import SegmentationAdapter
from .models import PraNet, PraNetElite, UNET
from .polypgen import get_polypgen_loaders


@BENCHMARK_REGISTRY.register("polypgen", "polyp")
class PolypGenBenchmark(ContinualBenchmark):
    """PolypGen2021 Multi-Center Domain-Incremental medical image segmentation benchmark."""

    def build_tasks(self) -> List[TaskSplit]:
        data_cfg = self.cfg.get("data", {})
        raw_tasks = get_polypgen_loaders(
            dataroot=str(data_cfg.get("data_root", r"D:\data\PolypGen2021_MultiCenterData_v3")),
            batch_size=int(data_cfg.get("batch_size", 8)),
            trainsize=int(data_cfg.get("trainsize", 256)),
            ratio_set=tuple(data_cfg.get("ratio_set", (0.8, 0.2, 0.0))),
            domain_order=data_cfg.get("domain_order"),
            shuffle=bool(data_cfg.get("shuffle", True)),
            drop_last=bool(data_cfg.get("drop_last", True)),
            num_workers=int(data_cfg.get("num_workers", 0)),
            pin_memory=bool(data_cfg.get("pin_memory", False)),
            seed=int(self.cfg.get("seed", 1)),
        )
        return [
            TaskSplit(
                task_id=item["task_id"],
                name=item["name"],
                train_loader=item["train_loader"],
                val_loader=item["val_loader"],
                test_loader=item["test_loader"],
                fisher_loader=item["fisher_loader"],
                num_classes=1,
                meta={"image_root": item["image_root"], "gt_root": item["gt_root"]},
            )
            for item in raw_tasks
        ]

    def build_model(self, tasks: Sequence[TaskSplit], device: torch.device) -> nn.Module:
        model_cfg = self.cfg.get("model", {})
        name = str(model_cfg.get("name", "pranet")).lower()
        kwargs = dict(model_cfg.get("kwargs", {}))
        pretrained = bool(model_cfg.get("pretrained", True))
        pretrained_path = model_cfg.get("pretrained_path")

        if name == "pranet":
            model = PraNet(
                channel=int(kwargs.get("channel", 32)),
                task_num=None,
                pretrained=pretrained,
                pretrained_path=pretrained_path,
            )
        elif name == "pranet_cl":
            model = PraNet(
                channel=int(kwargs.get("channel", 32)),
                task_num=len(tasks),
                pretrained=pretrained,
                pretrained_path=pretrained_path,
            )
        elif name == "pranet_elite":
            model = PraNetElite(
                channel=int(kwargs.get("channel", 16)),
                pretrained=pretrained,
                pretrained_path=pretrained_path,
            )
        elif name == "unet":
            model = UNET(
                task_num=len(tasks),
                in_channels=int(kwargs.get("in_channels", 3)),
                out_channels=int(kwargs.get("out_channels", 1)),
                features=list(kwargs.get("features", [64, 128, 256, 512])),
            )
        else:
            raise ValueError(
                f"Unsupported segmentation model '{name}'. Choose from [pranet, pranet_cl, pranet_elite, unet]."
            )
        return model.to(device)

    def build_adapter(self) -> TaskAdapter:
        model_cfg = self.cfg.get("model", {})
        data_cfg = self.cfg.get("data", {})
        train_cfg = self.cfg.get("train", {})
        return SegmentationAdapter(
            model_name=str(model_cfg.get("name", "pranet")),
            trainsize=int(data_cfg.get("trainsize", 256)),
            multiscale=bool(train_cfg.get("multiscale", False)),
            multiscale_step_per_scale=bool(train_cfg.get("multiscale_step_per_scale", False)),
            aux_loss_weight=float(train_cfg.get("aux_loss_weight", 1.0)),
            aux_loss_weight_after_t0=train_cfg.get("aux_loss_weight_after_t0"),
            use_aux_fisher=bool(train_cfg.get("use_aux_fisher", False)),
            threshold=float(train_cfg.get("eval_threshold", 0.5)),
        )

    def default_ignore_substrings(self) -> Tuple[str, ...]:
        model_name = str(self.cfg.get("model", {}).get("name", "pranet")).lower()
        return ("last.", "resnet.fc") if model_name == "pranet_cl" else ("resnet.fc",)
