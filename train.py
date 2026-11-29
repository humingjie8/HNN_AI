import csv
import json
import os
from datetime import datetime
from typing import Dict, List, Set

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import get_train_parser, resolve_train_defaults
from continual import HippocampalConsolidator, estimate_importance
from data import build_dataloaders
from models import build_model
from utils import (
    AvgMeter,
    adjust_lr,
    clip_gradient,
    compute_cl_metrics,
    get_device,
    set_seed,
    structure_loss,
)


def is_classification_task(dataset: str) -> bool:
    return dataset.lower() in {'cifar100'}


def get_ignored_keywords(opt) -> Set[str]:
    if is_classification_task(opt.dataset):
        return {'heads'}
    ignored = {'last', 'ra2_conv1', 'ra2_conv2', 'ra2_conv3', 'ra2_conv4'}
    if not opt.protect_shared_ra:
        ignored.update({
            'ra4_conv1', 'ra4_conv2', 'ra4_conv3', 'ra4_conv4', 'ra4_conv5',
            'ra3_conv1', 'ra3_conv2', 'ra3_conv3', 'ra3_conv4',
        })
    return ignored


def compute_task_loss(model, batch, task_id: int, device: torch.device, opt) -> torch.Tensor:
    inputs, targets = batch
    inputs = inputs.to(device)
    targets = targets.to(device)

    if is_classification_task(opt.dataset):
        logits = model(inputs, task_id=task_id)
        return F.cross_entropy(logits, targets.long())

    if opt.model == 'pranet':
        map5, map4, map3, map2 = model(inputs)
        return (
            structure_loss(map2[task_id], targets)
            + structure_loss(map3, targets)
            + structure_loss(map4, targets)
            + structure_loss(map5, targets)
        )

    outputs = model(inputs)
    return structure_loss(outputs[task_id], targets)


def compute_task_output(model, batch, task_id: int, device: torch.device, opt) -> torch.Tensor:
    inputs, _ = batch
    inputs = inputs.to(device)
    if is_classification_task(opt.dataset):
        return model(inputs, task_id=task_id)
    if opt.model == 'pranet':
        _, _, _, map2 = model(inputs)
        return map2[task_id]
    return model(inputs)[task_id]


@torch.no_grad()
def evaluate_classification_task(model: nn.Module, loader, task_id: int, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    correct, total = 0, 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device).long()
        preds = model(inputs, task_id=task_id).argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += int(targets.size(0))
    model.train(was_training)
    return 100.0 * correct / max(total, 1)


def _save_matrix_csv(path: str, matrix: np.ndarray, row_names: List[str], col_names: List[str]) -> None:
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['after_task'] + col_names)
        for r_name, row in zip(row_names, matrix):
            writer.writerow([r_name] + [f'{val:.4f}' if not np.isnan(val) else '' for val in row])


def train(opt, data_loaders_override=None) -> str:
    opt = resolve_train_defaults(opt)
    set_seed(opt.seed)
    device = get_device(opt.device)
    is_cls = is_classification_task(opt.dataset)
    print(f'[Info] Dataset={opt.dataset} | Model={opt.model} | Method={opt.method} | Device={device}')

    data_loaders = (
        data_loaders_override
        if data_loaders_override is not None
        else build_dataloaders(opt, pin_memory=(device.type == 'cuda'))
    )
    task_num = len(data_loaders)
    task_names = [d['name'] for d in data_loaders]
    print(f'[Info] Discovered {task_num} tasks: {task_names}')

    model_kwargs = {}
    if is_cls:
        model_kwargs['classes_per_task'] = [d['num_classes'] for d in data_loaders]
    model = build_model(opt.model, task_num=task_num, **model_kwargs).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    consolidator = HippocampalConsolidator(
        method=opt.method,
        lambda_cl=opt.lambda_cl,
        tau_min=opt.tau_min,
        tau_max=opt.tau_max,
        tau_uniform=opt.tau_uniform,
        tau_gamma=opt.tau_gamma,
        continuous_decay=(not opt.no_continuous_decay),
        reconsolidation_eta=opt.reconsolidation_eta,
        anchor_mode=opt.anchor_mode,
        norm_importance=opt.norm_importance,
        ignored_keywords=get_ignored_keywords(opt),
        device=device,
    )

    folder_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_path = os.path.join(opt.save_root, opt.exp_name, opt.method, folder_time)
    os.makedirs(save_path, exist_ok=True)

    with open(os.path.join(save_path, 'train_params.json'), 'w', encoding='utf-8') as f:
        json.dump(vars(opt), f, indent=2, ensure_ascii=False)
    print(f'[Info] Experiment artifacts will be saved to: {save_path}')

    loss_csv_path = os.path.join(save_path, 'loss_history.csv')
    with open(loss_csv_path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(['task', 'task_name', 'epoch', 'task_loss', 'cl_loss'])

    tau_csv_path = os.path.join(save_path, 'tau_stats.csv')
    with open(tau_csv_path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow([
            'task', 'task_name', 'tau_mean', 'tau_std', 'tau_eff', 'active_ratio', 'tau_min', 'tau_max',
        ])

    acc_matrix = np.full((task_num, task_num), np.nan, dtype=np.float64) if is_cls else None
    size_rates = [0.75, 1.0, 1.25] if (not is_cls and opt.model == 'pranet') else [1.0]

    print('#' * 20, 'Start Training', '#' * 20)
    for t, loaders in enumerate(data_loaders):
        task_name = loaders['name']
        train_loader = loaders['train_loader']
        total_step = len(train_loader)
        print(f'\n--- Task [{t}/{task_num - 1}]: {task_name} ({len(train_loader.dataset)} samples, {total_step} steps) ---')

        model.train()
        for i_epoch in range(1, opt.epoch + 1):
            adjust_lr(optimizer, opt.lr, i_epoch, opt.decay_rate, opt.decay_epoch)

            # Dynamically update O(1) stiffness A_m(t) and anchor bar_theta_m(t) for this epoch
            consolidator.prepare_epoch(current_task_id=t, epoch=i_epoch - 1, total_epochs=opt.epoch)

            task_loss_meter = AvgMeter()
            cl_loss_meter = AvgMeter()

            for step, (inputs_raw, targets_raw) in enumerate(train_loader, start=1):
                for rate in size_rates:
                    optimizer.zero_grad(set_to_none=True)
                    inputs = inputs_raw.to(device)
                    targets = targets_raw.to(device)

                    if rate != 1.0:
                        trainsize = int(round(opt.trainsize * rate / 32) * 32)
                        inputs = F.interpolate(inputs, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                        targets = F.interpolate(targets, size=(trainsize, trainsize), mode='bilinear', align_corners=True)

                    task_loss = compute_task_loss(model, (inputs, targets), t, device, opt)
                    cl_loss = consolidator.penalty(model) if t > 0 else torch.tensor(0.0, device=device)
                    total_loss = task_loss + cl_loss

                    total_loss.backward()
                    if opt.clip > 0:
                        clip_gradient(optimizer, opt.clip)
                    optimizer.step()

                    if rate == 1.0:
                        bs = inputs.size(0)
                        task_loss_meter.update(task_loss.detach(), bs)
                        if t > 0 and opt.method != 'BP':
                            cl_loss_meter.update(cl_loss.detach(), bs)

                if step == total_step or (not is_cls and step % 5 == 0):
                    print(
                        f'Task [{t}] {datetime.now().strftime("%H:%M:%S")} '
                        f'Epoch [{i_epoch:03d}/{opt.epoch:03d}] Step [{step:04d}/{total_step:04d}] '
                        f'[TaskLoss: {task_loss_meter.show():.4f}, CL: {cl_loss_meter.show():.4f}]'
                    )

            with open(loss_csv_path, 'a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow([t, task_name, i_epoch, task_loss_meter.show(), cl_loss_meter.show()])

            if opt.save_ckpt and i_epoch == opt.epoch:
                ckpt_prefix = 'PraNet' if not is_cls else opt.model
                ckpt_path = os.path.join(save_path, f'{ckpt_prefix}-{t}-{i_epoch}.pth')
                torch.save(model.state_dict(), ckpt_path)
                print(f'[Saving Snapshot] {ckpt_path}')

        # Online evaluation for classification benchmarks after each task
        if is_cls:
            for eval_t, eval_loaders in enumerate(data_loaders):
                acc = evaluate_classification_task(model, eval_loaders['test_loader'], eval_t, device)
                acc_matrix[t, eval_t] = acc
            seen_mean = float(np.mean(acc_matrix[t, :t + 1]))
            print(
                f'[Eval] After Task {t} ({task_name}): '
                f'CurrentAcc={acc_matrix[t, t]:.2f}% | SeenAvgAcc={seen_mean:.2f}%'
            )

        # End of task: estimate parameter importance and update episodic memory
        if opt.method != 'BP':
            importance_dict = estimate_importance(
                backend=opt.importance,
                model=model,
                data_loader=train_loader,
                device=device,
                task_id=t,
                loss_fn=lambda m, b, tid, dev: compute_task_loss(m, b, tid, dev, opt),
                output_fn=lambda m, b, tid, dev: compute_task_output(m, b, tid, dev, opt),
            )
            consolidator.after_task(model, importance_dict, task_id=t)
            tau_stats = consolidator.get_tau_stats()
            if tau_stats:
                print(
                    f'[Consolidator] Task {t} recorded ({opt.method}/{opt.importance}) | '
                    f'tau_mean={tau_stats["tau_mean"]:.3f}, tau_std={tau_stats["tau_std"]:.3f}, '
                    f'tau_eff={tau_stats["tau_eff"]:.3f}, active={tau_stats["active_ratio"] * 100:.1f}%, '
                    f'tau_range=[{tau_stats["tau_min"]:.3f}, {tau_stats["tau_max"]:.3f}]'
                )
                with open(tau_csv_path, 'a', newline='', encoding='utf-8') as f:
                    csv.writer(f).writerow([
                        t,
                        task_name,
                        tau_stats['tau_mean'],
                        tau_stats['tau_std'],
                        tau_stats['tau_eff'],
                        tau_stats['active_ratio'],
                        tau_stats['tau_min'],
                        tau_stats['tau_max'],
                    ])

    if is_cls and acc_matrix is not None:
        _save_matrix_csv(os.path.join(save_path, 'acc_matrix.csv'), acc_matrix, task_names, task_names)
        cl_metrics = compute_cl_metrics(acc_matrix)
        summary_path = os.path.join(save_path, 'cl_summary.csv')
        with open(summary_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Value'])
            for k, v in cl_metrics.items():
                writer.writerow([k, f'{v:.4f}'])
        print('\n[Continual Learning Summary (Classification)]')
        print(f'  AAC (Avg Accuracy):     {cl_metrics["AAC"]:.2f}%')
        print(f'  BWT (Memory Stability): {cl_metrics["BWT"]:+.2f}%')
        print(f'  FWT (Forward Transfer): {cl_metrics["FWT"]:.2f}%')
        print(f'[Info] Saved acc_matrix.csv and cl_summary.csv to: {save_path}')

    if opt.save_importance and opt.method != 'BP':
        state_path = os.path.join(save_path, 'consolidator_state.pth')
        torch.save(consolidator.state_dict(), state_path)
        print(f'[Info] Consolidator state saved to: {state_path}')

    return save_path


if __name__ == '__main__':
    parser = get_train_parser()
    args = parser.parse_args()
    train(args)
