"""Unified single-method training entry point for BOTH CIFAR-100 and PolypGen."""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.algorithms import ALGO_REGISTRY  # noqa: E402
from src.engine import ContinualRunner  # noqa: E402
from src.utils.config import compose_experiment_config  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="HNN_AI unified continual learning trainer")
    parser.add_argument(
        "--benchmark",
        type=str,
        required=True,
        help="Path to benchmark YAML (e.g., configs/benchmarks/cifar100_cil.yaml)",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default=None,
        help="Path to algorithm YAML (e.g., configs/algorithms/hnn_power.yaml) OR registered algorithm name",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional explicit directory to store run outputs",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Dot-notation config overrides, e.g. train.nepochs=10 algorithm.randomize_rate=0.2",
    )
    parser.add_argument(
        "--list_algorithms",
        action="store_true",
        help="Print all registered continual learning algorithms and exit",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list_algorithms:
        print("Registered algorithms:", ALGO_REGISTRY.list())
        return

    algo_cfg_path = None
    overrides = list(args.override or [])
    if args.algorithm:
        if os.path.isfile(args.algorithm):
            algo_cfg_path = args.algorithm
        else:
            overrides.insert(0, f"algorithm.name={args.algorithm}")

    cfg = compose_experiment_config(
        benchmark_cfg_path=args.benchmark,
        algorithm_cfg_path=algo_cfg_path,
        overrides=overrides,
    )
    runner = ContinualRunner(cfg)
    runner.run(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
