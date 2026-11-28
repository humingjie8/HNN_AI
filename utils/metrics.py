from typing import Dict, Optional
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def emeasure(FM: np.ndarray, GT: np.ndarray) -> float:
    """Enhanced-alignment Measure (E-measure)."""
    FM = FM.astype(bool)
    GT = GT.astype(bool)
    dFM = FM.astype(float)
    dGT = GT.astype(float)

    if np.sum(dGT) == 0:
        enhanced_matrix = 1.0 - dFM
    elif np.sum(~GT) == 0:
        enhanced_matrix = dFM
    else:
        align_FM = dFM - np.mean(dFM)
        align_GT = dGT - np.mean(dGT)
        align_matrix = (
            2.0 * (align_GT * align_FM) / (align_GT ** 2 + align_FM ** 2 + np.finfo(float).eps)
        )
        enhanced_matrix = ((align_matrix + 1.0) ** 2) / 4.0

    h, w = GT.shape
    return float(np.sum(enhanced_matrix) / (w * h - 1 + np.finfo(float).eps))


def cal_mae(smap: np.ndarray, gt_img: np.ndarray) -> float:
    """Mean Absolute Error between continuous prediction in [0, 1] and binary GT."""
    if smap.shape[:2] != gt_img.shape[:2]:
        raise ValueError('Saliency map and ground truth image have different sizes!')
    if gt_img.dtype != np.bool_:
        gt_img = gt_img > 128 if gt_img.ndim == 2 else gt_img[:, :, 0] > 128

    smap = smap.astype(np.float64)
    fg_pixels = smap[gt_img]
    fg_err_sum = len(fg_pixels) - np.sum(fg_pixels)
    bg_err_sum = np.sum(smap[~gt_img])
    return float((fg_err_sum + bg_err_sum) / gt_img.size)


def fmeasure_calc(sMap: np.ndarray, gtMap: np.ndarray, gtsize, threshold: float):
    """Compute (precision, recall, specificity, dice, fmeasure, iou) at a threshold."""
    threshold = min(threshold, 1.0)
    pred = sMap >= threshold
    gt = gtMap.astype(bool)

    tp = int(np.sum(pred & gt))
    num_pred = int(np.sum(pred))
    num_obj = int(np.sum(gt))
    num_neg_pred = int(np.sum(~pred))

    fn = num_obj - tp
    fp = num_pred - tp
    tn = num_neg_pred - fn

    if tp == 0:
        return 0.0, 0.0, (tn / (tn + fp) if (tn + fp) > 0 else 0.0), 0.0, 0.0, 0.0

    iou_val = tp / (fn + num_pred)
    precision = tp / num_pred
    recall = tp / num_obj
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    dice = 2.0 * tp / (num_obj + num_pred)
    fmeasure = (2.0 * precision * recall) / (precision + recall)
    return precision, recall, specificity, dice, fmeasure, iou_val


def original_wfb(FG: np.ndarray, GT: np.ndarray) -> float:
    """Weighted F-beta measure (WFb)."""
    if FG.dtype != np.float64:
        FG = FG.astype(np.float64)
    GT_bool = GT.astype(bool)
    dGT = GT_bool.astype(np.float64)

    if np.sum(GT_bool) == 0:
        return 0.0

    E = np.abs(FG - dGT)
    Dst, IDXT = distance_transform_edt(~GT_bool, return_indices=True)

    Et = E.copy()
    Et[~GT_bool] = Et[tuple(IDXT[:, ~GT_bool])]

    EA = gaussian_filter(Et, sigma=5)
    MIN_E_EA = E.copy()
    mask = GT_bool & (EA < E)
    MIN_E_EA[mask] = EA[mask]

    B = np.ones(GT.shape, dtype=np.float64)
    B[~GT_bool] = 2.0 - np.exp(np.log(0.5) / 5.0 * Dst[~GT_bool])
    Ew = MIN_E_EA * B

    TPw = np.sum(dGT) - np.sum(Ew[GT_bool])
    FPw = np.sum(Ew[~GT_bool])

    R = 1.0 - np.mean(Ew[GT_bool])
    P = TPw / (np.finfo(float).eps + TPw + FPw)
    return float(2.0 * (R * P) / (np.finfo(float).eps + R + P))


def _s_object(prediction: np.ndarray, GT: np.ndarray) -> float:
    def _obj_sim(pred_part: np.ndarray, mask: np.ndarray) -> float:
        if pred_part.size == 0 or not np.any(mask):
            return 0.0
        x = np.mean(pred_part[mask])
        sigma_x = np.std(pred_part[mask])
        return float(2.0 * x / (x ** 2 + 1.0 + sigma_x + np.finfo(float).eps))

    pred_fg = np.where(GT, prediction, 0.0)
    pred_bg = np.where(~GT, 1.0 - prediction, 0.0)
    u = float(np.mean(GT))
    return u * _obj_sim(pred_fg, GT) + (1.0 - u) * _obj_sim(pred_bg, ~GT)


def _s_region(prediction: np.ndarray, GT: np.ndarray) -> float:
    rows, cols = GT.shape
    total = np.sum(GT)
    if total == 0:
        X, Y = round(cols / 2), round(rows / 2)
    else:
        X = int(round(np.sum(np.sum(GT, axis=0) * np.arange(cols)) / total))
        Y = int(round(np.sum(np.sum(GT, axis=1) * np.arange(rows)) / total))

    area = rows * cols
    w1 = (X * Y) / area
    w2 = ((cols - X) * Y) / area
    w3 = (X * (rows - Y)) / area
    w4 = 1.0 - w1 - w2 - w3

    def _ssim(p: np.ndarray, g: np.ndarray) -> float:
        if p.size == 0:
            return 0.0
        dg = g.astype(np.float64)
        p = p.astype(np.float64)
        x, y = np.mean(p), np.mean(dg)
        sx2, sy2 = np.var(p), np.var(dg)
        sxy = np.mean((p - x) * (dg - y))
        alpha = 4.0 * x * y * sxy
        beta = (x ** 2 + y ** 2) * (sx2 + sy2)
        if alpha != 0:
            return float(alpha / (beta + np.finfo(float).eps))
        return 1.0 if beta == 0 else 0.0

    q1 = _ssim(prediction[:Y, :X], GT[:Y, :X])
    q2 = _ssim(prediction[:Y, X:], GT[:Y, X:])
    q3 = _ssim(prediction[Y:, :X], GT[Y:, :X])
    q4 = _ssim(prediction[Y:, X:], GT[Y:, X:])
    return float(w1 * q1 + w2 * q2 + w3 * q3 + w4 * q4)


def structure_measure(prediction: np.ndarray, GT: np.ndarray) -> float:
    """Structure-measure (S-measure)."""
    prediction = prediction.astype(np.float64)
    GT = GT.astype(bool)
    y = float(np.mean(GT))
    if y == 0.0:
        return float(1.0 - np.mean(prediction))
    if y == 1.0:
        return float(np.mean(prediction))
    q = 0.5 * _s_object(prediction, GT) + 0.5 * _s_region(prediction, GT)
    return float(max(q, 0.0))


def compute_cl_metrics(
    perf_matrix: np.ndarray,
    single_task_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute standard continual learning summary metrics from a T x T matrix R.

    R[t, i] is the performance (e.g., Mean Dice or Accuracy) on task i after
    finishing training on task t.
    """
    R = np.asarray(perf_matrix, dtype=np.float64)
    T = R.shape[0]
    if T == 0:
        return {'AAC': float('nan'), 'BWT': float('nan'), 'FWT': float('nan')}

    # Average performance across all tasks after the final task
    aac = float(np.nanmean(R[T - 1, :]))

    # Backward Transfer (memory stability)
    if T > 1:
        bwt = float(np.nanmean([R[T - 1, i] - R[i, i] for i in range(T - 1)]))
    else:
        bwt = 0.0

    # Forward Transfer (learning plasticity)
    if T > 1:
        if single_task_scores is not None:
            baseline = np.asarray(single_task_scores, dtype=np.float64)
            fwt = float(np.nanmean([R[i - 1, i] - baseline[i] for i in range(1, T)]))
        else:
            # Zero-shot forward performance before training on task i (if evaluated)
            upper = [R[i - 1, i] for i in range(1, T) if not np.isnan(R[i - 1, i])]
            fwt = float(np.mean(upper)) if upper else float('nan')
    else:
        fwt = 0.0

    return {'AAC': aac, 'BWT': bwt, 'FWT': fwt}
