"""Quantitative segmentation metrics (Dice, IoU, MAE, S-measure, E-measure, WFb)."""

from typing import Dict, Tuple

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter


def batch_dice_iou(
    logits: torch.Tensor,
    masks: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> Tuple[float, float]:
    """Fast GPU/CPU mean Dice and IoU over a batch of segmentation predictions."""
    probs = torch.sigmoid(logits.float())
    preds = (probs >= threshold).float()
    gts = (masks.float() >= 0.5).float()

    dims = (1, 2, 3)
    inter = (preds * gts).sum(dim=dims)
    pred_sum = preds.sum(dim=dims)
    gt_sum = gts.sum(dim=dims)
    union = pred_sum + gt_sum - inter

    dice = (2.0 * inter + eps) / (pred_sum + gt_sum + eps)
    iou = (inter + eps) / (union + eps)
    return float(dice.mean().item()), float(iou.mean().item())


def emeasure(fm: np.ndarray, gt: np.ndarray) -> float:
    fm_b = fm.astype(bool)
    gt_b = gt.astype(bool)
    d_fm = fm_b.astype(float)
    d_gt = gt_b.astype(float)

    if np.sum(d_gt) == 0:
        enhanced = 1.0 - d_fm
    elif np.sum(~gt_b) == 0:
        enhanced = d_fm
    else:
        align_fm = d_fm - np.mean(d_fm)
        align_gt = d_gt - np.mean(d_gt)
        align = 2.0 * (align_gt * align_fm) / (align_gt ** 2 + align_fm ** 2 + np.finfo(float).eps)
        enhanced = ((align + 1.0) ** 2) / 4.0

    h, w = gt_b.shape
    return float(np.sum(enhanced) / (w * h - 1 + np.finfo(float).eps))


def cal_mae(smap: np.ndarray, gt_img: np.ndarray) -> float:
    if smap.shape[:2] != gt_img.shape[:2]:
        raise ValueError("Saliency map and ground truth image have different sizes.")
    if gt_img.dtype != np.bool_:
        gt_img = gt_img > 128 if gt_img.ndim == 2 else gt_img[:, :, 0] > 128

    smap = smap.astype(np.float64)
    fg = smap[gt_img]
    fg_err = len(fg) - np.sum(fg)
    bg_err = np.sum(smap[~gt_img])
    return float((fg_err + bg_err) / gt_img.size)


def fmeasure_calc(smap: np.ndarray, gt_map: np.ndarray, threshold: float):
    threshold = min(threshold, 1.0)
    pred = smap >= threshold
    gt = gt_map.astype(bool)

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


def original_wfb(fg: np.ndarray, gt: np.ndarray) -> float:
    fg = fg.astype(np.float64)
    gt_b = gt.astype(bool)
    d_gt = gt_b.astype(np.float64)
    if np.sum(gt_b) == 0:
        return 0.0

    err = np.abs(fg - d_gt)
    dst, idxt = distance_transform_edt(~gt_b, return_indices=True)
    et = err.copy()
    et[~gt_b] = et[tuple(idxt[:, ~gt_b])]
    ea = gaussian_filter(et, sigma=5)
    min_e = err.copy()
    mask = gt_b & (ea < err)
    min_e[mask] = ea[mask]

    b = np.ones(gt.shape, dtype=np.float64)
    b[~gt_b] = 2.0 - np.exp(np.log(0.5) / 5.0 * dst[~gt_b])
    ew = min_e * b

    tpw = np.sum(d_gt) - np.sum(ew[gt_b])
    fpw = np.sum(ew[~gt_b])
    recall = 1.0 - np.mean(ew[gt_b])
    precision = tpw / (np.finfo(float).eps + tpw + fpw)
    return float(2.0 * (recall * precision) / (np.finfo(float).eps + recall + precision))


def _s_object(prediction: np.ndarray, gt: np.ndarray) -> float:
    def _obj_sim(pred_part: np.ndarray, mask: np.ndarray) -> float:
        if pred_part.size == 0 or not np.any(mask):
            return 0.0
        x = np.mean(pred_part[mask])
        sigma_x = np.std(pred_part[mask])
        return float(2.0 * x / (x ** 2 + 1.0 + sigma_x + np.finfo(float).eps))

    pred_fg = np.where(gt, prediction, 0.0)
    pred_bg = np.where(~gt, 1.0 - prediction, 0.0)
    u = float(np.mean(gt))
    return u * _obj_sim(pred_fg, gt) + (1.0 - u) * _obj_sim(pred_bg, ~gt)


def _s_region(prediction: np.ndarray, gt: np.ndarray) -> float:
    rows, cols = gt.shape
    total = np.sum(gt)
    if total == 0:
        x_c, y_c = round(cols / 2), round(rows / 2)
    else:
        x_c = int(round(np.sum(np.sum(gt, axis=0) * np.arange(cols)) / total))
        y_c = int(round(np.sum(np.sum(gt, axis=1) * np.arange(rows)) / total))

    area = rows * cols
    w1 = (x_c * y_c) / area
    w2 = ((cols - x_c) * y_c) / area
    w3 = (x_c * (rows - y_c)) / area
    w4 = 1.0 - w1 - w2 - w3

    def _ssim(p: np.ndarray, g: np.ndarray) -> float:
        if p.size == 0:
            return 0.0
        dg = g.astype(np.float64)
        p = p.astype(np.float64)
        mx, my = np.mean(p), np.mean(dg)
        sx2, sy2 = np.var(p), np.var(dg)
        sxy = np.mean((p - mx) * (dg - my))
        alpha = 4.0 * mx * my * sxy
        beta = (mx ** 2 + my ** 2) * (sx2 + sy2)
        if alpha != 0:
            return float(alpha / (beta + np.finfo(float).eps))
        return 1.0 if beta == 0 else 0.0

    q1 = _ssim(prediction[:y_c, :x_c], gt[:y_c, :x_c])
    q2 = _ssim(prediction[:y_c, x_c:], gt[:y_c, x_c:])
    q3 = _ssim(prediction[y_c:, :x_c], gt[y_c:, :x_c])
    q4 = _ssim(prediction[y_c:, x_c:], gt[y_c:, x_c:])
    return float(w1 * q1 + w2 * q2 + w3 * q3 + w4 * q4)


def structure_measure(prediction: np.ndarray, gt: np.ndarray) -> float:
    prediction = prediction.astype(np.float64)
    gt_b = gt.astype(bool)
    y = float(np.mean(gt_b))
    if y == 0.0:
        return float(1.0 - np.mean(prediction))
    if y == 1.0:
        return float(np.mean(prediction))
    return float(max(0.5 * _s_object(prediction, gt_b) + 0.5 * _s_region(prediction, gt_b), 0.0))


def evaluate_prediction_pair(prob_map: np.ndarray, gt_map: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute full PraNet evaluation suite on a single normalized [0, 1] prob map and binary GT."""
    gt_bin = (gt_map > 0.5) if gt_map.max() <= 1.0 else (gt_map > 128)
    _, _, _, dice, _, iou = fmeasure_calc(prob_map, gt_bin, threshold=threshold)
    mae = cal_mae(prob_map, gt_bin)
    sm = structure_measure(prob_map, gt_bin)
    em = emeasure(prob_map >= threshold, gt_bin)
    wfb = original_wfb(prob_map, gt_bin)
    return {"dice": dice, "iou": iou, "mae": mae, "s_measure": sm, "e_measure": em, "wfb": wfb}
