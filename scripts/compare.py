"""Unified fair multi-method comparison runner sharing an identical Task 0 checkpoint."""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine import SuiteRunner  # noqa: E402
from src.utils.config import apply_dot_overrides, deep_merge, load_yaml  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Run a shared-Task-0 continual learning comparison suite")
    parser.add_argument(
        "--suite",
        type=str,
        required=True,
        help="Path to suite YAML (e.g., configs/suites/suite_cifar100.yaml)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional output directory for the suite",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Dot-notation overrides applied to the shared benchmark config",
    )
    return parser.parse_args()


def _resolve_path(path: str) -> str:
    if os.path.isabs(path) or os.path.isfile(path):
        return path
    return os.path.join(ROOT, path)


def main():
    args = parse_args()
    suite_cfg = load_yaml(_resolve_path(args.suite))

    bench_path = _resolve_path(suite_cfg["benchmark_config"])
    base_cfg = load_yaml(bench_path)
    base_cfg = apply_dot_overrides(base_cfg, args.override)

    method_cfgs = []
    for entry in suite_cfg.get("methods", []):
        algo_block = {}
        if "config" in entry and entry["config"]:
            loaded = load_yaml(_resolve_path(entry["config"]))
            algo_block = loaded["algorithm"] if "algorithm" in loaded else loaded
        if "algorithm" in entry and isinstance(entry["algorithm"], dict):
            algo_block = deep_merge(algo_block, entry["algorithm"])
        if "overrides" in entry and isinstance(entry["overrides"], dict):
            algo_block = deep_merge(algo_block, entry["overrides"])
        method_cfgs.append({
            "label": entry.get("label", algo_block.get("name", "method")),
            "algorithm": algo_block,
        })

    runner = SuiteRunner(base_cfg=base_cfg, method_cfgs=method_cfgs)
    runner.run(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
