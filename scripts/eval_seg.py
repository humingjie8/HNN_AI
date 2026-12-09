"""Standalone quantitative evaluation script for saved PolypGen segmentation checkpoints.

Computes full PraNet metrics (Dice, IoU, MAE, S-measure, E-measure, WFb) across
all task checkpoints to produce the complete T x T domain-incremental matrix.
"""

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.benchmarks.segmentation import PolypGenBenchmark, evaluate_prediction_pair  # noqa: E402
from src.engine.metrics import compute_cl_summary, save_matrix_csv, save_summary_csv  # noqa: E402
from src.utils.common import resolve_device  # noqa: E402
from src.utils.config import apply_dot_overrides, load_yaml  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate saved PolypGen segmentation checkpoints")
    parser.add_argument("--config", type=str, required=True, help="Path to run config.yaml or benchmark YAML")
    parser.add_argument("--ckpt_dir", type=str, required=True, help="Directory containing task_{t}_best.pth files")
    parser.add_argument("--output_dir", type=str, default=None, help="Where to save detailed evaluation CSVs")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--override", nargs="*", default=[])
    return parser.parse_args()


@torch.no_grad()
def eval_full_metrics(model, loader, task_id, model_name, device, threshold=0.5):
    model.eval()
    buckets = {k: [] for k in ("dice", "iou", "mae", "s_measure", "e_measure", "wfb")}

    for images, gts in loader:
        images = images.to(device)
        outputs = model(images)
        if model_name == "unet":
            logits = outputs
        else:
            lateral_map_2 = outputs[-1]
            logits = lateral_map_2[task_id] if isinstance(lateral_map_2, (list, tuple)) else lateral_map_2

        probs = torch.sigmoid(logits).cpu().numpy()
        gts_np = gts.cpu().numpy()
        for b in range(probs.shape[0]):
            res = evaluate_prediction_pair(probs[b, 0], gts_np[b, 0], threshold=threshold)
            for k, v in res.items():
                buckets[k].append(v)

    return {k: (float(np.mean(v)) if v else 0.0) for k, v in buckets.items()}


def main():
    args = parse_args()
    cfg = apply_dot_overrides(load_yaml(args.config), args.override)
    device = resolve_device(str(cfg.get("device", "auto")))
    bench = PolypGenBenchmark(cfg)
    tasks = bench.build_tasks()
    model = bench.build_model(tasks, device)
    model_name = str(cfg.get("model", {}).get("name", "pranet")).lower()

    T = len(tasks)
    task_names = [t.name for t in tasks]
    dice_mat = np.full((T, T), np.nan, dtype=np.float64)
    iou_mat = np.full((T, T), np.nan, dtype=np.float64)
    detail_rows = []

    for t in range(T):
        ckpt_path = os.path.join(args.ckpt_dir, f"task_{t}_best.pth")
        if not os.path.isfile(ckpt_path):
            print(f"[Eval] Missing checkpoint {ckpt_path}, skipping task {t}.")
            continue
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state, strict=True)
        for j in range(t + 1):
            metrics = eval_full_metrics(
                model, tasks[j].test_loader, j, model_name, device, threshold=args.threshold
            )
            dice_mat[t, j] = metrics["dice"]
            iou_mat[t, j] = metrics["iou"]
            detail_rows.append({
                "after_task": t,
                "after_domain": task_names[t],
                "eval_task": j,
                "eval_domain": task_names[j],
                **metrics,
            })
            print(
                f"  After T{t} ({task_names[t]}) -> Eval T{j} ({task_names[j]}): "
                f"Dice={metrics['dice']:.4f}, IoU={metrics['iou']:.4f}, "
                f"MAE={metrics['mae']:.4f}, Sm={metrics['s_measure']:.4f}, Em={metrics['e_measure']:.4f}"
            )

    out_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(args.ckpt_dir)), "full_eval")
    os.makedirs(out_dir, exist_ok=True)
    save_matrix_csv(dice_mat, task_names, os.path.join(out_dir, "dice_matrix.csv"))
    save_matrix_csv(iou_mat, task_names, os.path.join(out_dir, "iou_matrix.csv"))
    save_summary_csv(detail_rows, os.path.join(out_dir, "detailed_metrics.csv"))
    save_summary_csv(
        [
            {"metric": "dice", **compute_cl_summary(dice_mat)},
            {"metric": "iou", **compute_cl_summary(iou_mat)},
        ],
        os.path.join(out_dir, "cl_summary_full.csv"),
    )
    print(f"[Eval] Saved full segmentation evaluation to {out_dir}")


if __name__ == "__main__":
    main()
