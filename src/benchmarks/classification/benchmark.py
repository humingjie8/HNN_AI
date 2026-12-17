from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from src.utils.registry import BENCHMARK_REGISTRY, MODEL_REGISTRY

from ..base import ContinualBenchmark, TaskAdapter, TaskSplit
from .adapter import ClassificationAdapter
from .dataloaders.cifar100 import get_cifar100_loaders
from .dataloaders.clear100 import get_clear100_loaders
from .models import (  # noqa: F401
    AGSNetCNN,
    AlexNetCIFAR,
    ResNet18CIFAR,
    ResNet18GN32,
    build_convnext_tiny,
    build_resnet18,
    build_resnet50,
)


@BENCHMARK_REGISTRY.register("cifar100", "r_cifar100", "s_cifar100")
class CIFAR100Benchmark(ContinualBenchmark):
    """CIFAR-100 Class/Task-Incremental benchmark (R-CIFAR-100 random or S-CIFAR-100 superclass)."""

    def build_tasks(self) -> List[TaskSplit]:
        data_cfg = self.cfg.get("data", {})
        bench_name = str(self.cfg.get("benchmark", "cifar100")).lower()
        default_split = "superclass" if bench_name == "s_cifar100" else "random"

        raw_tasks = get_cifar100_loaders(
            dataroot=str(data_cfg.get("data_root", "./data")),
            batch_size=int(data_cfg.get("batch_size", 64)),
            split=str(data_cfg.get("split", default_split)),
            task_num=int(data_cfg.get("task_num", 20)),
            val_ratio=float(data_cfg.get("val_ratio", 0.0)),
            num_workers=int(data_cfg.get("num_workers", 0)),
            pin_memory=bool(data_cfg.get("pin_memory", False)),
            seed=int(self.cfg.get("seed", 0)),
            augment=bool(data_cfg.get("augment", True)),
            download=bool(data_cfg.get("download", True)),
        )
        return [
            TaskSplit(
                task_id=item["task_id"],
                name=item["name"],
                train_loader=item["train_loader"],
                val_loader=item["val_loader"],
                test_loader=item["test_loader"],
                fisher_loader=item["fisher_loader"],
                num_classes=item["num_classes"],
                meta={"class_ids": item["class_ids"]},
            )
            for item in raw_tasks
        ]

    def build_model(self, tasks: Sequence[TaskSplit], device: torch.device) -> nn.Module:
        model_cfg = self.cfg.get("model", {})
        name = str(model_cfg.get("name", "agsnet_cnn")).lower()
        kwargs = dict(model_cfg.get("kwargs", {}))
        taskcla = [(t.task_id, int(t.num_classes or 5)) for t in tasks]
        inputsize = tuple(model_cfg.get("inputsize", (3, 32, 32)))
        cls = MODEL_REGISTRY.get(name)
        return cls(inputsize=inputsize, taskcla=taskcla, **kwargs).to(device)

    def build_adapter(self) -> TaskAdapter:
        return ClassificationAdapter(multi_head=True)

    def default_ignore_substrings(self) -> Tuple[str, ...]:
        return ("last.", "heads.")


@BENCHMARK_REGISTRY.register("clear100", "clear100_dil")
class CLEAR100Benchmark(ContinualBenchmark):
    """CLEAR-100 temporal Domain-Incremental visual classification benchmark (11 buckets x 100 classes)."""

    def build_tasks(self) -> List[TaskSplit]:
        data_cfg = self.cfg.get("data", {})
        raw_tasks = get_clear100_loaders(
            dataroot=str(data_cfg.get("data_root", "./data")),
            train_dir=data_cfg.get("train_dir"),
            test_dir=data_cfg.get("test_dir"),
            batch_size=int(data_cfg.get("batch_size", 64)),
            img_size=int(data_cfg.get("img_size", 224)),
            bucket_ids=data_cfg.get("bucket_ids"),
            val_ratio=float(data_cfg.get("val_ratio", 0.1)),
            augment=bool(data_cfg.get("augment", True)),
            num_workers=int(data_cfg.get("num_workers", 4)),
            pin_memory=bool(data_cfg.get("pin_memory", True)),
            drop_last=bool(data_cfg.get("drop_last", False)),
            seed=int(self.cfg.get("seed", 0)),
            max_samples_per_bucket=int(data_cfg.get("max_samples_per_bucket", 0)),
        )
        return [
            TaskSplit(
                task_id=item["task_id"],
                name=item["name"],
                train_loader=item["train_loader"],
                val_loader=item["val_loader"],
                test_loader=item["test_loader"],
                fisher_loader=item["fisher_loader"],
                num_classes=item["num_classes"],
                meta={"bucket_id": item["bucket_id"], "class_names": item["class_names"]},
            )
            for item in raw_tasks
        ]

    def build_model(self, tasks: Sequence[TaskSplit], device: torch.device) -> nn.Module:
        model_cfg = self.cfg.get("model", {})
        name = str(model_cfg.get("name", "resnet18")).lower()
        kwargs = dict(model_cfg.get("kwargs", {}))
        num_classes = int(tasks[0].num_classes or 100)
        pretrained = bool(model_cfg.get("pretrained", False))
        pretrained_path = model_cfg.get("pretrained_path")
        cls = MODEL_REGISTRY.get(name)
        return cls(
            num_classes=num_classes,
            pretrained=pretrained,
            pretrained_path=pretrained_path,
            **kwargs,
        ).to(device)

    def build_adapter(self) -> TaskAdapter:
        return ClassificationAdapter(multi_head=False)

    def default_ignore_substrings(self) -> Tuple[str, ...]:
        return ()
