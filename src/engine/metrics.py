import csv
import os
from typing import Dict, List, Optional, Sequence

import numpy as np


def compute_cl_summary(
    perf_matrix: np.ndarray,
    single_task_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute continual learning summary metrics from a T x T performance matrix R.

    R[t, j] is the evaluation score (e.g., Acc for CIFAR-100 or mDice for PolypGen)
    on task/domain `j` immediately after finishing training on task/domain `t`.
    """
    R = np.asarray(perf_matrix, dtype=np.float64)
    T = R.shape[0]
    if T == 0:
        return {"AAC": float("nan"), "BWT": float("nan"), "Forgetting": float("nan"), "FWT": float("nan")}

    aac = float(np.nanmean(R[T - 1, :]))

    if T > 1:
        bwt = float(np.nanmean([R[T - 1, i] - R[i, i] for i in range(T - 1)]))
        forgetting_terms = []
        for i in range(T - 1):
            col_before_end = R[i : T - 1, i]
            if np.any(~np.isnan(col_before_end)):
                forgetting_terms.append(float(np.nanmax(col_before_end) - R[T - 1, i]))
        forgetting = float(np.mean(forgetting_terms)) if forgetting_terms else 0.0
    else:
        bwt = 0.0
        forgetting = 0.0

    if T > 1:
        if single_task_scores is not None:
            base = np.asarray(single_task_scores, dtype=np.float64)
            fwt = float(np.nanmean([R[i - 1, i] - base[i] for i in range(1, T)]))
        else:
            upper = [R[i - 1, i] for i in range(1, T) if not np.isnan(R[i - 1, i])]
            fwt = float(np.mean(upper)) if upper else float("nan")
    else:
        fwt = 0.0

    return {
        "AAC": aac,
        "BWT": bwt,
        "Forgetting": forgetting,
        "FWT": fwt,
    }


def save_matrix_csv(
    matrix: np.ndarray,
    task_names: Sequence[str],
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    T = matrix.shape[0]
    headers = ["after_task"] + [f"{i}:{task_names[i]}" for i in range(T)]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for t in range(T):
            row = [f"{t}:{task_names[t]}"] + [
                "" if np.isnan(matrix[t, j]) else f"{matrix[t, j]:.6f}" for j in range(T)
            ]
            writer.writerow(row)


def save_summary_csv(rows: List[Dict], out_path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
