import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import torch


def normalize(traj):
    arr = np.array(traj, dtype=np.float64)
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)


def find_weight_path(save_dir, next_task, epoch_idx):
    for prefix in ('PraNet', 'Pranet', 'UNET'):
        candidate = os.path.join(save_dir, f'{prefix}-{next_task}-{epoch_idx}.pth')
        if os.path.exists(candidate):
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description='Track Top-k Fisher parameter weight trajectories across tasks')
    parser.add_argument(
        '--save_dir',
        type=str,
        default='snapshots_polyp_gen/PraNet_Res2Net/ewc_vo2/20251001_225228',
        help='Directory containing checkpoints and fisher_dict.pth',
    )
    parser.add_argument('--num_tasks', type=int, default=6)
    parser.add_argument('--epoch_interval', type=int, default=5)
    parser.add_argument('--max_epoch', type=int, default=100)
    parser.add_argument('--topk_list', type=int, nargs='+', default=[1, 3, 5, 7, 9])
    parser.add_argument(
        '--no_dedup',
        action='store_true',
        help='Allow duplicate parameter names across tasks (reproduces legacy cal.py behavior)',
    )
    args = parser.parse_args()

    dedup = not args.no_dedup
    fisher_dict = torch.load(os.path.join(args.save_dir, 'fisher_dict.pth'), map_location='cpu')
    color_list = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'cyan', 'magenta']

    for top_k in args.topk_list:
        print(f"Processing for top_k={top_k} (dedup={dedup})...")
        topk_param_names_per_task = []
        already_selected = set()

        for task_id in range(args.num_tasks):
            fisher = fisher_dict[task_id]
            sorted_names = sorted(fisher, key=lambda n: fisher[n].abs().sum().item(), reverse=True)
            if dedup:
                repeated = [name for name in sorted_names[:top_k] if name in already_selected]
                if repeated:
                    print(f"Task {task_id} 有重复参数名: {repeated}")
                candidates = [name for name in sorted_names if name not in already_selected]
                selected = candidates[:top_k]
                already_selected.update(selected)
            else:
                selected = sorted_names[:top_k]
            topk_param_names_per_task.append(selected)

        param_trajectories_per_task = [{} for _ in range(args.num_tasks)]
        for task_id in range(args.num_tasks):
            if task_id >= args.num_tasks - 2:
                print(f"Skipping tracking for Task {task_id}")
                continue
            tracked_names = topk_param_names_per_task[task_id]
            for next_task in range(task_id + 1, args.num_tasks):
                for epoch in range(args.epoch_interval, args.max_epoch + 1, args.epoch_interval):
                    weight_path = find_weight_path(args.save_dir, next_task, epoch - 1)
                    if weight_path is None:
                        continue
                    state_dict = torch.load(weight_path, map_location='cpu')
                    for name in tracked_names:
                        if name not in state_dict:
                            continue
                        param_trajectories_per_task[task_id].setdefault(name, [])
                        value = state_dict[name]
                        val = value.item() if value.numel() == 1 else value.flatten()[0].item()
                        param_trajectories_per_task[task_id][name].append(val)

        mean_traj_dict = {}
        plt.figure(figsize=(14, 8))
        for task_id in range(args.num_tasks):
            all_trajs = list(param_trajectories_per_task[task_id].values())
            if not all_trajs:
                continue
            min_len = min(len(traj) for traj in all_trajs)
            all_trajs = [gaussian_filter1d(normalize(traj[:min_len]), sigma=2) for traj in all_trajs]
            mean_traj = np.mean(all_trajs, axis=0)

            start_idx = (task_id + 1) * (args.max_epoch // args.epoch_interval)
            x = np.arange(start_idx, start_idx + min_len)
            mean_traj_dict[f"Task{task_id}"] = mean_traj
            plt.plot(
                x,
                mean_traj,
                color=color_list[task_id % len(color_list)],
                linewidth=2,
                label=f'Task {task_id} Mean',
            )

        plt.xlabel('Global Epoch Index')
        plt.ylabel('Weight Value (mean, normalized & smoothed)')
        plt.title(f'All Tasks Top-{top_k} Param Mean Trajectory (in following tasks)')
        plt.legend()
        plt.tight_layout()

        suffix = '' if dedup else '_noout'
        fig_path = os.path.join(args.save_dir, f'all_tasks_top{suffix}{top_k}_param_trajectory.png')
        plt.savefig(fig_path)
        plt.close()
        print(f"Saved combined plot at {fig_path}")

        df_mean = pd.DataFrame({k: pd.Series(v) for k, v in mean_traj_dict.items()})
        csv_path = os.path.join(args.save_dir, f'all_tasks_top{suffix}{top_k}_mean_traj.csv')
        df_mean.to_csv(csv_path, index=False)
        print(f"Saved mean trajectories to {csv_path}")


if __name__ == '__main__':
    main()
