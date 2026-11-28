import os
import re
from typing import List

import numpy as np
import pandas as pd
from skimage import color, io
from skimage.transform import resize

from configs import get_eval_parser
from data import get_image_mask_folder_paths
from utils.metrics import (
    cal_mae,
    compute_cl_metrics,
    emeasure,
    fmeasure_calc,
    original_wfb,
    structure_measure,
)


def sort_checkpoints(weights_dir: str) -> List[str]:
    pattern = re.compile(r'PraNet-(\d+)-(\d+)\.pth$')
    matched = []
    for fname in os.listdir(weights_dir):
        if fname.startswith('PraNet-') and fname.endswith('.pth'):
            m = pattern.match(fname)
            sort_key = (int(m.group(1)), int(m.group(2))) if m else (10**9, 10**9)
            matched.append((sort_key, os.path.join(weights_dir, fname)))
    matched.sort(key=lambda item: item[0])
    return [path for _, path in matched]


def run_evaluation(opt) -> None:
    _, task_names = get_image_mask_folder_paths(opt.data_root)
    if not task_names:
        raise ValueError(f'No task folders found under {opt.data_root}')

    weight_files = sort_checkpoints(opt.weights_dir)
    if not weight_files:
        raise FileNotFoundError(f'No PraNet-*.pth checkpoints found in {opt.weights_dir}')

    result_map_root = os.path.join(opt.weights_dir, 'results', opt.method)
    eval_root = os.path.join(opt.weights_dir, 'EvaluateResults_polyp_gen', opt.method)
    os.makedirs(eval_root, exist_ok=True)

    thresholds = np.linspace(1.0, 0.0, opt.num_thresholds)
    num_ckpts = len(weight_files)
    num_tasks = len(task_names)

    # Continual learning performance matrices: R[ckpt_idx, task_idx]
    dice_matrix = np.full((num_ckpts, num_tasks), np.nan, dtype=np.float64)
    iou_matrix = np.full((num_ckpts, num_tasks), np.nan, dtype=np.float64)
    sm_matrix = np.full((num_ckpts, num_tasks), np.nan, dtype=np.float64)

    for weight_idx, weight_file in enumerate(weight_files):
        model_name = os.path.splitext(os.path.basename(weight_file))[0]

        for task_idx, task_name in enumerate(task_names):
            if (not opt.eval_future_tasks) and (task_idx > weight_idx):
                continue

            gt_dir = os.path.join(result_map_root, model_name, task_name, 'masks')
            pred_dir = os.path.join(result_map_root, model_name, task_name, 'outputs')
            if not (os.path.isdir(gt_dir) and os.path.isdir(pred_dir)):
                print(f'[Warn] Missing results for ({model_name}, {task_name}), skipping.')
                continue

            img_files = sorted(f for f in os.listdir(pred_dir) if f.lower().endswith('.png'))
            img_num = len(img_files)
            if img_num == 0:
                continue

            res_mat_dir = os.path.join(eval_root, model_name, f'{task_name}-mat')
            os.makedirs(res_mat_dir, exist_ok=True)
            res_txt_path = os.path.join(eval_root, model_name, f'{task_name}_result.txt')

            threshold_fmeasure = np.zeros((img_num, len(thresholds)))
            threshold_emeasure = np.zeros((img_num, len(thresholds)))
            threshold_iou = np.zeros((img_num, len(thresholds)))
            threshold_precision = np.zeros((img_num, len(thresholds)))
            threshold_recall = np.zeros((img_num, len(thresholds)))
            threshold_sensitivity = np.zeros((img_num, len(thresholds)))
            threshold_specificity = np.zeros((img_num, len(thresholds)))
            threshold_dice = np.zeros((img_num, len(thresholds)))

            smeasure_vals = np.zeros(img_num)
            wfmeasure_vals = np.zeros(img_num)
            mae_vals = np.zeros(img_num)

            print(f'[Eval] Checkpoint={model_name}, Task={task_name} ({img_num} images)')
            for i, img_file in enumerate(img_files):
                gt = io.imread(os.path.join(gt_dir, img_file))
                if gt.ndim > 2:
                    gt = color.rgb2gray(gt) * 255.0
                gt_bin = gt > 128

                resmap = io.imread(os.path.join(pred_dir, img_file))
                if resmap.ndim > 2:
                    resmap = color.rgb2gray(resmap)
                if resmap.shape[:2] != gt_bin.shape[:2]:
                    resmap = resize(resmap, gt_bin.shape, anti_aliasing=True)

                resmap = resmap.astype(np.float64)
                denom = resmap.max() - resmap.min()
                resmap = (resmap - resmap.min()) / denom if denom > 1e-12 else np.zeros_like(resmap)

                smeasure_vals[i] = structure_measure(resmap, gt_bin)
                wfmeasure_vals[i] = original_wfb(resmap, gt_bin)
                mae_vals[i] = cal_mae(resmap, gt_bin)

                for t_idx, thr in enumerate(thresholds):
                    pr, rec, spe, dic, fm, iou_v = fmeasure_calc(resmap, gt_bin, gt_bin.shape, thr)
                    threshold_precision[i, t_idx] = pr
                    threshold_recall[i, t_idx] = rec
                    threshold_sensitivity[i, t_idx] = rec
                    threshold_specificity[i, t_idx] = spe
                    threshold_dice[i, t_idx] = dic
                    threshold_fmeasure[i, t_idx] = fm
                    threshold_iou[i, t_idx] = iou_v
                    threshold_emeasure[i, t_idx] = emeasure(resmap >= thr, gt_bin)

            col_e = np.mean(threshold_emeasure, axis=0)
            col_sen = np.mean(threshold_sensitivity, axis=0)
            col_spe = np.mean(threshold_specificity, axis=0)
            col_dic = np.mean(threshold_dice, axis=0)
            col_iou = np.mean(threshold_iou, axis=0)

            summary = {
                'MAE': float(np.mean(mae_vals)),
                'S-measure': float(np.mean(smeasure_vals)),
                'Weighted F-measure': float(np.nanmean(wfmeasure_vals)),
                'Mean E-measure': float(np.mean(col_e)),
                'Max E-measure': float(np.max(col_e)),
                'Mean Sensitivity': float(np.mean(col_sen)),
                'Max Sensitivity': float(np.max(col_sen)),
                'Mean Specificity': float(np.mean(col_spe)),
                'Max Specificity': float(np.max(col_spe)),
                'Mean Dice': float(np.mean(col_dic)),
                'Max Dice': float(np.max(col_dic)),
                'Mean IoU': float(np.mean(col_iou)),
                'Max IoU': float(np.max(col_iou)),
            }

            dice_matrix[weight_idx, task_idx] = summary['Mean Dice']
            iou_matrix[weight_idx, task_idx] = summary['Mean IoU']
            sm_matrix[weight_idx, task_idx] = summary['S-measure']

            excel_path = os.path.join(res_mat_dir, 'evaluation_results.xlsx')
            with pd.ExcelWriter(excel_path) as writer:
                for metric_name, data_arr in {
                    'F-measure': threshold_fmeasure,
                    'E-measure': threshold_emeasure,
                    'IoU': threshold_iou,
                    'Precision': threshold_precision,
                    'Recall': threshold_recall,
                    'Sensitivity': threshold_sensitivity,
                    'Specificity': threshold_specificity,
                    'Dice': threshold_dice,
                }.items():
                    df = pd.DataFrame(data_arr, columns=thresholds, index=img_files)
                    df.index.name = 'Image Name'
                    df.columns.name = 'Thresholds'
                    df.to_excel(writer, sheet_name=metric_name)

                pd.DataFrame(summary, index=['Value']).to_excel(writer, sheet_name='Summary')

            with open(res_txt_path, 'w', encoding='utf-8') as f:
                for k, v in summary.items():
                    f.write(f'{k}: {v:.6f}\n')

    # Save continual learning task matrices and AAC / BWT / FWT summary
    ckpt_labels = [os.path.splitext(os.path.basename(p))[0] for p in weight_files]
    pd.DataFrame(dice_matrix, index=ckpt_labels, columns=task_names).to_csv(
        os.path.join(eval_root, 'cl_matrix_mean_dice.csv')
    )
    pd.DataFrame(iou_matrix, index=ckpt_labels, columns=task_names).to_csv(
        os.path.join(eval_root, 'cl_matrix_mean_iou.csv')
    )
    pd.DataFrame(sm_matrix, index=ckpt_labels, columns=task_names).to_csv(
        os.path.join(eval_root, 'cl_matrix_smeasure.csv')
    )

    cl_summary = {
        'Mean_Dice': compute_cl_metrics(dice_matrix),
        'Mean_IoU': compute_cl_metrics(iou_matrix),
        'S_measure': compute_cl_metrics(sm_matrix),
    }
    cl_summary_df = pd.DataFrame(cl_summary).T
    cl_summary_path = os.path.join(eval_root, 'cl_summary.csv')
    cl_summary_df.to_csv(cl_summary_path)
    print('\n[Continual Learning Summary]')
    print(cl_summary_df)
    print(f'[Info] Saved CL summary to: {cl_summary_path}')


if __name__ == '__main__':
    parser = get_eval_parser()
    args = parser.parse_args()
    run_evaluation(args)
