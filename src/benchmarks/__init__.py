from typing import Any, Dict

from src.utils.registry import BENCHMARK_REGISTRY

from .base import ContinualBenchmark, TaskAdapter, TaskSplit
from .classification import CIFAR100Benchmark, CLEAR100Benchmark
from .segmentation import PolypGenBenchmark


def build_benchmark(cfg: Dict[str, Any]) -> ContinualBenchmark:
    name = str(cfg.get("benchmark", "cifar100")).lower()
    cls = BENCHMARK_REGISTRY.get(name)
    return cls(cfg)


__all__ = [
    "BENCHMARK_REGISTRY",
    "ContinualBenchmark",
    "TaskAdapter",
    "TaskSplit",
    "CIFAR100Benchmark",
    "CLEAR100Benchmark",
    "PolypGenBenchmark",
    "build_benchmark",
]
