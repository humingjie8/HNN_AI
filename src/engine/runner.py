from copy import deepcopy
from datetime import datetime
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from src.algorithms import ParameterFilter, build_algorithm
from src.benchmarks import ContinualBenchmark, TaskAdapter, TaskSplit, build_benchmark
from src.utils.common import (
    compute_weight_differences,
    get_model_state,
    resolve_device,
    save_model_state,
    seed_everything,
    set_model_state,
)
from src.utils.config import deep_merge, save_yaml

from .metrics import compute_cl_summary, save_matrix_csv, save_summary_csv
from .trainer import SingleTaskTrainer


class ContinualRunner:
    """Runs a full continual learning experiment across all tasks/domains for one algorithm."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.device = resolve_device(str(cfg.get("device", "auto")))
        self.seed = int(cfg.get("seed", 0))

    def _should_save_step(self, task_id: int, total_tasks: int, policy: str, every: int) -> bool:
        if policy == "all":
            return True
        if policy == "first_last":
            return task_id == 0 or task_id == total_tasks - 1
        if policy == "milestone":
            return task_id == 0 or task_id == total_tasks - 1 or (task_id % max(1, every) == 0)
        return False

    def run(
        self,
        benchmark: Optional[ContinualBenchmark] = None,
        tasks: Optional[List[TaskSplit]] = None,
        initial_task0_state: Optional[Dict[str, torch.Tensor]] = None,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        seed_everything(self.seed, deterministic=bool(self.cfg.get("deterministic", True)))

        bench = benchmark or build_benchmark(self.cfg)
        task_list = tasks if tasks is not None else bench.build_tasks()
        adapter: TaskAdapter = bench.build_adapter()
        model = bench.build_model(task_list, self.device)

        algo_cfg = dict(self.cfg.get("algorithm", {}))
        algo_name = str(algo_cfg.get("name", "ewc")).lower()

        if output_dir is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            bench_name = str(self.cfg.get("benchmark", "exp")).lower()
            out_root = str(self.cfg.get("output_root", "runs"))
            output_dir = os.path.join(out_root, bench_name, f"{ts}_{algo_name}_seed{self.seed}")
        os.makedirs(output_dir, exist_ok=True)
        save_yaml(self.cfg, os.path.join(output_dir, "config.yaml"))

        ignore_substrings = tuple(
            algo_cfg.get("ignore_substrings", bench.default_ignore_substrings())
        )
        pfilter = ParameterFilter(
            ignore_substrings=ignore_substrings,
            exclude_bn=bool(algo_cfg.get("exclude_bn", False)),
        )
        algorithm = build_algorithm(
            name=algo_name,
            model=model,
            cfg=algo_cfg,
            device=self.device,
            param_filter=pfilter,
            save_dir=os.path.join(output_dir, "fisher"),
        )

        train_cfg = dict(self.cfg.get("train", {}))
        trainer = SingleTaskTrainer(train_cfg, self.device)
        save_policy = str(train_cfg.get("save_policy", "all")).lower()
        save_every = int(train_cfg.get("save_every", 5))
        save_weight_diff = bool(train_cfg.get("save_weight_diff", False))
        eval_future_fwt = bool(train_cfg.get("eval_fwt", False))
        eval_all_tasks = bool(train_cfg.get("eval_all_tasks", False))
        eval_train_split = bool(train_cfg.get("eval_train_split", False))

        skip_task0 = bool(train_cfg.get("skip_task0_train", False))
        shared_ckpt_path = train_cfg.get("shared_task0_checkpoint", "")

        T = len(task_list)
        task_names = [t.name for t in task_list]
        perf_matrix = np.full((T, T), np.nan, dtype=np.float64)
        loss_matrix = np.full((T, T), np.nan, dtype=np.float64)
        train_perf_matrix = np.full((T, T), np.nan, dtype=np.float64) if eval_train_split else None
        full_perf_matrix = np.full((T, T), np.nan, dtype=np.float64) if eval_train_split else None
        all_history: List[Dict[str, Any]] = []
        diagnostics_rows: List[Dict[str, Any]] = []

        print(
            f"\n==================== Running [{algo_name}] on [{self.cfg.get('benchmark')}] "
            f"({T} tasks, device={self.device}) ====================",
            flush=True,
        )

        for t, task in enumerate(task_list):
            prev_params = {
                n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
            }

            if t == 0 and (initial_task0_state is not None or (skip_task0 and shared_ckpt_path)):
                if initial_task0_state is not None:
                    set_model_state(model, initial_task0_state)
                    print("  [Task 0] Loaded shared in-memory Task 0 checkpoint; computing importance only.", flush=True)
                else:
                    state = torch.load(shared_ckpt_path, map_location=self.device)
                    set_model_state(model, state)
                    print(f"  [Task 0] Loaded shared checkpoint from {shared_ckpt_path}; computing importance only.", flush=True)
                fisher_loader = task.fisher_loader or task.train_loader
                algorithm.compute_importance_only(t, fisher_loader, adapter)
            else:
                algorithm.before_task(t)
                hist = trainer.fit_task(model, task, adapter, algorithm, save_dir=output_dir)
                all_history.extend(hist)
                fisher_loader = task.fisher_loader or task.train_loader
                algorithm.after_task(t, fisher_loader, adapter)

            if self._should_save_step(t, T, save_policy, save_every):
                save_model_state(model, os.path.join(output_dir, "checkpoints", f"task_{t}_best.pth"))
                algorithm.save_importance(t, os.path.join(output_dir, "fisher"))
                if save_weight_diff and t > 0:
                    diffs = compute_weight_differences(model, prev_params)
                    torch.save(diffs, os.path.join(output_dir, "checkpoints", f"task_{t}_diff.pth"))

            diag = algorithm.get_diagnostics()
            if diag:
                diagnostics_rows.append({"task_id": t, "task_name": task.name, **diag})

            # Evaluate on all tasks seen so far (optionally next task for FWT, or all T tasks)
            if eval_all_tasks:
                eval_limit = T
            elif eval_future_fwt:
                eval_limit = min(T, t + 2)
            else:
                eval_limit = t + 1
            row_strs = []
            for j in range(eval_limit):
                res = adapter.evaluate(
                    model, task_list[j].test_loader, j, self.device, use_amp=trainer.use_amp
                )
                perf_matrix[t, j] = float(res["main_metric"])
                loss_matrix[t, j] = float(res["loss"])
                row_strs.append(f"T{j}:{res['main_metric']:.4f}")
            avg_seen = float(np.nanmean(perf_matrix[t, : t + 1]))
            avg_all_str = (
                f" | AvgAll({adapter.main_metric_name})={float(np.nanmean(perf_matrix[t, :])):.4f}"
                if eval_all_tasks
                else ""
            )
            print(
                f"  >>> After Task {t} ({task.name}) | AvgSeen({adapter.main_metric_name})={avg_seen:.4f}"
                f"{avg_all_str} | {' '.join(row_strs)}",
                flush=True,
            )

            if eval_train_split and train_perf_matrix is not None and full_perf_matrix is not None:
                tr_row_strs = []
                full_row_strs = []
                for j in range(eval_limit):
                    tr_loader = task_list[j].fisher_loader or task_list[j].train_loader
                    tr_res = adapter.evaluate(
                        model, tr_loader, j, self.device, use_amp=trainer.use_amp
                    )
                    tr_m = float(tr_res["main_metric"])
                    te_m = float(perf_matrix[t, j])
                    n_tr = len(getattr(tr_loader, "dataset", [])) or max(1, len(tr_loader))
                    n_te = len(getattr(task_list[j].test_loader, "dataset", [])) or max(
                        1, len(task_list[j].test_loader)
                    )
                    full_m = (tr_m * n_tr + te_m * n_te) / float(max(1, n_tr + n_te))
                    train_perf_matrix[t, j] = tr_m
                    full_perf_matrix[t, j] = full_m
                    tr_row_strs.append(f"T{j}:{tr_m:.4f}")
                    full_row_strs.append(f"T{j}:{full_m:.4f}")
                avg_seen_tr = float(np.nanmean(train_perf_matrix[t, : t + 1]))
                avg_seen_full = float(np.nanmean(full_perf_matrix[t, : t + 1]))
                print(
                    f"  >>> [Train/Full] After Task {t} ({task.name}) | "
                    f"AvgSeenTrain={avg_seen_tr:.4f} | AvgSeenFull={avg_seen_full:.4f} | "
                    f"Full: {' '.join(full_row_strs)}",
                    flush=True,
                )

        summary = compute_cl_summary(perf_matrix)
        summary_row = {
            "algorithm": algo_name,
            "benchmark": self.cfg.get("benchmark"),
            "metric": adapter.main_metric_name,
            "seed": self.seed,
            **summary,
            "output_dir": output_dir,
        }

        save_matrix_csv(perf_matrix, task_names, os.path.join(output_dir, "metrics_matrix.csv"))
        save_matrix_csv(loss_matrix, task_names, os.path.join(output_dir, "loss_matrix.csv"))
        save_summary_csv([summary_row], os.path.join(output_dir, "cl_summary.csv"))
        save_summary_csv(all_history, os.path.join(output_dir, "train_history.csv"))
        if eval_train_split and train_perf_matrix is not None and full_perf_matrix is not None:
            tr_summary = compute_cl_summary(train_perf_matrix)
            full_summary = compute_cl_summary(full_perf_matrix)
            save_matrix_csv(
                train_perf_matrix, task_names, os.path.join(output_dir, "train_metrics_matrix.csv")
            )
            save_matrix_csv(
                full_perf_matrix, task_names, os.path.join(output_dir, "full_metrics_matrix.csv")
            )
            save_summary_csv(
                [
                    {
                        "algorithm": algo_name,
                        "benchmark": self.cfg.get("benchmark"),
                        "metric": f"train_{adapter.main_metric_name}",
                        "seed": self.seed,
                        **tr_summary,
                        "output_dir": output_dir,
                    }
                ],
                os.path.join(output_dir, "train_cl_summary.csv"),
            )
            save_summary_csv(
                [
                    {
                        "algorithm": algo_name,
                        "benchmark": self.cfg.get("benchmark"),
                        "metric": f"full_{adapter.main_metric_name}",
                        "seed": self.seed,
                        **full_summary,
                        "output_dir": output_dir,
                    }
                ],
                os.path.join(output_dir, "full_cl_summary.csv"),
            )
        if diagnostics_rows:
            save_summary_csv(diagnostics_rows, os.path.join(output_dir, "diagnostics.csv"))

        print(
            f"==================== Finished [{algo_name}] | "
            f"AAC={summary['AAC']:.4f} | BWT={summary['BWT']:+.4f} | "
            f"Forgetting={summary['Forgetting']:.4f} ====================\n",
            flush=True,
        )

        return {
            "summary": summary_row,
            "perf_matrix": perf_matrix,
            "loss_matrix": loss_matrix,
            "final_state": get_model_state(model),
            "output_dir": output_dir,
        }


class SuiteRunner:
    """Fair multi-method comparison runner sharing an identical Task 0 checkpoint.

    Upgrades the `--skip_task1_train` + `--compare_methods` workflow from
    `vo2_sim_snn/main_cnnv2.py` into a first-class engine for BOTH CIFAR-100 & PolypGen.
    """

    def __init__(self, base_cfg: Dict[str, Any], method_cfgs: Sequence[Dict[str, Any]]):
        self.base_cfg = base_cfg
        self.method_cfgs = list(method_cfgs)

    def run(self, output_dir: Optional[str] = None) -> List[Dict[str, Any]]:
        seed = int(self.base_cfg.get("seed", 0))
        seed_everything(seed, deterministic=bool(self.base_cfg.get("deterministic", True)))
        device = resolve_device(str(self.base_cfg.get("device", "auto")))

        bench = build_benchmark(self.base_cfg)
        tasks = bench.build_tasks()
        adapter = bench.build_adapter()

        if output_dir is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            bench_name = str(self.base_cfg.get("benchmark", "suite")).lower()
            out_root = str(self.base_cfg.get("output_root", "runs"))
            output_dir = os.path.join(out_root, bench_name, f"{ts}_suite_seed{seed}")
        os.makedirs(output_dir, exist_ok=True)

        # Step 1: Prepare shared Task 0 weights once so every method starts identically
        train_cfg = dict(self.base_cfg.get("train", {}))
        shared_ckpt = train_cfg.get("shared_task0_checkpoint", "")
        if shared_ckpt and os.path.isfile(shared_ckpt):
            shared_task0_state = torch.load(shared_ckpt, map_location="cpu")
            print(f"[Suite] Loaded existing shared Task 0 checkpoint: {shared_ckpt}", flush=True)
        else:
            print("[Suite] Training shared Task 0 model once for fair multi-method comparison...", flush=True)
            base_model = bench.build_model(tasks, device)
            bp_algo = build_algorithm("finetune", base_model, {}, device)
            trainer = SingleTaskTrainer(train_cfg, device)
            trainer.fit_task(base_model, tasks[0], adapter, bp_algo, save_dir=output_dir)
            shared_task0_state = get_model_state(base_model)
            save_model_state(shared_task0_state, os.path.join(output_dir, "shared_task0.pth"))

        # Step 2: Run each method from the exact same Task 0 weights
        summaries: List[Dict[str, Any]] = []
        for idx, m_cfg in enumerate(self.method_cfgs):
            algo_block = m_cfg["algorithm"] if "algorithm" in m_cfg else m_cfg
            label = str(m_cfg.get("label", algo_block.get("name", f"method_{idx}")))
            merged_cfg = deep_merge(self.base_cfg, {"algorithm": algo_block})
            method_dir = os.path.join(output_dir, f"{idx:02d}_{label}")
            runner = ContinualRunner(merged_cfg)
            result = runner.run(
                benchmark=bench,
                tasks=tasks,
                initial_task0_state=deepcopy(shared_task0_state),
                output_dir=method_dir,
            )
            row = dict(result["summary"])
            row["label"] = label
            summaries.append(row)

        save_summary_csv(summaries, os.path.join(output_dir, "suite_comparison.csv"))
        print(f"[Suite] Comparison summary saved to {os.path.join(output_dir, 'suite_comparison.csv')}", flush=True)
        return summaries
