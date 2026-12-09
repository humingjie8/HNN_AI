#文件实现的功能是针对最新的任务模型在其的对应的子数据集中的不同扰动方向的损失表现。相较于V2版本，V3版本使用的多种方法的权重进行统一计算
# 控制随机扰动方向对于不同权重文件是相同的。
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
# Use non-interactive backend to avoid Qt platform plugin issues on headless systems
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.autograd import Variable
import pandas as pd
# from utils.dataloader_cl_v2 import get_loaders
# from lib.PraNet_Res2Net_cl import PraNet
import torch.nn.functional as F
import os
import glob
import argparse
from arguments import get_args
import AGS_net
import linear_gpu as linear_gpu
from torch.utils.data import TensorDataset, DataLoader
import types

def find_pth_files(base_dir, filename):
    """
    Find all occurrences of a specific filename in all subdirectories of a given base directory.

    Args:
        base_dir (str): The base directory to start the search from.
        filename (str): The specific filename to search for.

    Returns:
        List of paths to the found files.
    """
    search_pattern = os.path.join(base_dir, '**', filename)
    pth_files = glob.glob(search_pattern, recursive=True)
    return pth_files

def perturb_params(params, directions, alpha, beta=None):
    """
    Perturb parameters along one or two directions.

    Args:
        params: the original parameters
        directions: list of direction tensors, can be one or two directions
        alpha: step size for the first direction
        beta: step size for the second direction (optional)

    Returns:
        new_params: perturbed parameters
    """
    new_params = []
    if len(directions) == 1:
        for param, d in zip(params, directions[0]):
            new_params.append(param + alpha * d)
    elif len(directions) == 2:
        assert beta is not None, "If two directions are provided, beta must be specified."
        for param, d1, d2 in zip(params, directions[0], directions[1]):
            new_params.append(param + alpha * d1 + beta * d2)
    else:
        raise ValueError("Directions should be a list of one or two direction tensors.")
    
    return new_params

def generate_random_direction(model, norm='layer'):
    """
    Generate a random direction with the same dimension as the model's parameters
    and normalize the direction.

    Args:
        model: the given trained model
        norm: normalization method, 'layer' | 'filter'

    Returns:
        direction: a random direction with the same dimension as the model's parameters.
    """
    direction = []
    
    # Generate random direction
    for param in model.parameters():
        random_dir = torch.randn_like(param)
        direction.append(random_dir)
    
    # Normalize the direction
    if norm == 'layer':
        # Normalize each layer's direction vector
        for i in range(len(direction)):
            direction[i] /= torch.norm(direction[i]) + 1e-10
    elif norm == 'filter':
        # Normalize each filter's direction vector
        for i, param in enumerate(model.parameters()):
            if param.dim() > 1:  # Only normalize filters (not biases or batch norm params)
                for j in range(param.shape[0]):
                    direction[i][j] /= torch.norm(direction[i][j]) + 1e-10
    else:
        raise ValueError(f"Unknown normalization method: {norm}")
    
    return direction

def generate_relative_direction(model, frac=0.5, eps=1e-12, seed=None):
    """
    Generate relative (zero-mean, orthogonal-to-parameter, layer-scaled) directions.

    Args:
        model: the PyTorch model
        frac: fraction of parameter tensors to perturb (0..1)
        eps: numerical stability
        seed: optional random seed for reproducibility

    Returns:
        directions: a list containing one list of direction tensors aligned with model.parameters()
    """
    if seed is not None:
        torch.manual_seed(seed)

    params = list(model.parameters())
    n = len(params)
    k = max(1, int(round(n * float(frac))))
    # choose indices to perturb
    idx_perm = torch.randperm(n)
    chosen = set(int(x) for x in idx_perm[:k].tolist())

    device = next(model.parameters()).device
    dirs = []
    for i, p in enumerate(params):
        p_data = p.detach()
        if i not in chosen:
            dirs.append(torch.zeros_like(p_data))
            continue
        r = torch.randn_like(p_data).to(device)
        # zero-mean to avoid global shift
        r = r - r.mean()
        # remove projection onto p to avoid pure scaling
        p_flat = p_data.view(-1)
        r_flat = r.view(-1)
        p_norm2 = (p_flat @ p_flat).item() + eps
        proj_coeff = (r_flat @ p_flat) / p_norm2
        r_flat = r_flat - proj_coeff * p_flat
        r = r_flat.view_as(p_data)
        r_norm = r.norm().item()
        if r_norm < 1e-10:
            dirs.append(torch.zeros_like(p_data))
            continue
        scale = (p_data.norm().item() + eps) / (r_norm + eps)
        d = r * scale
        dirs.append(d)
    return [dirs]

def generate_relative_direction(model, eps=1e-12):
    """
    为每个参数张量生成扰动 d，使得：
      - d.mean() == 0 （零均值，避免整体偏移）
      - d 与参数 p 正交： <p, d> == 0 （避免纯缩放）
      - ||d|| ~= ||p|| （按层尺度，使 alpha 可解释）
    返回：list of d tensors 对齐 model.parameters()
    """
    dirs = []
    device = next(model.parameters()).device
    for p in model.parameters():
        p_data = p.detach()
        r = torch.randn_like(p_data).to(device)
        # zero-mean
        r = r - r.mean()
        # remove projection onto p (avoid pure scaling)
        p_flat = p_data.view(-1)
        r_flat = r.view(-1)
        p_norm2 = (p_flat @ p_flat).item() + eps
        proj_coeff = (r_flat @ p_flat) / p_norm2
        r_flat = r_flat - proj_coeff * p_flat
        r = r_flat.view_as(p_data)
        # if nearly zero, fallback to zero tensor
        r_norm = r.norm().item()
        if r_norm < 1e-10:
            dirs.append(torch.zeros_like(p_data))
            continue
        # scale to parameter norm
        scale = (p_data.norm().item() + eps) / (r_norm + eps)
        d = r * scale
        dirs.append(d)
    return [dirs]  # keep same outer-list shape as existing code expects


def _get_param_vector(model, device='cpu'):
    return torch.cat([p.data.view(-1).to(device) for p in model.parameters()])

def _set_param_vector(model, vec):
    vec = vec.to(next(model.parameters()).device)
    idx = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[idx:idx+n].view_as(p.data))
        idx += n

def set_model_params(model, params):
    with torch.no_grad():
        for p, new_p in zip(model.parameters(), params):
            p.copy_(new_p)

def visualize_loss_landscape(model, data_loaders, alpha_range, steps, device='cuda', batch_size=256, use_split='train', criterion=None, num_directions=1, task_idx=None):
    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss()

    # If the caller passed the full `data` dict (mapping task index -> data dict),
    # convert it to a list of per-task data dicts in ascending task order.
    if isinstance(data_loaders, dict):
        # detect integer task keys
        task_keys = [k for k in data_loaders.keys() if isinstance(k, int)]
        if len(task_keys) > 0:
            task_keys = sorted(task_keys)
            data_loaders = [data_loaders[k] for k in task_keys]
        else:
            # keep as-is; later checks will raise if unsupported
            pass

    # prepare parameter vector and random direction (only for linear crossbar weights)
    model_device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model.to(model_device)

    # Get original model parameters
    original_params = [param.clone() for param in model.parameters()]

    # Determine which task index to evaluate (default: last task)
    if task_idx is None:
        if isinstance(data_loaders, (list, tuple)):
            task_idx = len(data_loaders) - 1
        else:
            # if dict with int keys, take max key
            try:
                keys = [k for k in data_loaders.keys() if isinstance(k, int)]
                task_idx = max(keys) if keys else 0
            except Exception:
                task_idx = 0

    # Generate multiple directions (each is a list of tensors aligned with model.parameters())
    num_directions = max(1, int(num_directions))
    directions_list = [generate_relative_direction(model) for _ in range(num_directions)]

    alpha_values = np.linspace(-alpha_range, alpha_range, steps)
    # loss_values shape: (num_directions, steps)
    loss_values = np.zeros((num_directions, steps), dtype=float)

    # helper to obtain a DataLoader from either an existing loader or the new data dict format
    def ensure_loader(loaders):
        # case A: caller passed {'train_loader': DataLoader}
        if isinstance(loaders, dict) and 'train_loader' in loaders:
            return loaders['train_loader']
        # case B: caller passed a data dict like data[t] with 'train'/'valid' tensors
        if isinstance(loaders, dict) and use_split in loaders and isinstance(loaders[use_split], dict):
            X = loaders[use_split]['x']
            Y = loaders[use_split]['y']
            # make sure tensors are on cpu for DataLoader; moved to device during eval
            dataset = TensorDataset(X.cpu(), Y.cpu())
            # try to match the neuron's internal batch size to avoid shape mismatch
            try:
                model_batch = int(getattr(model, 'neuron1').batch_size)
            except Exception:
                # fallback to provided batch_size or global args
                model_batch = int(batch_size if batch_size is not None else getattr(args, 'batch_size', 1))

            n = len(dataset)
            if n == 0:
                raise ValueError("Empty dataset for this task/split.")
            # If dataset smaller than neuron batch, use full dataset (do not drop)
            if n < model_batch:
                bs = n
                drop_last = False
            else:
                bs = model_batch
                drop_last = True

            return DataLoader(dataset, batch_size=bs, shuffle=False, drop_last=drop_last)
        raise ValueError("Unsupported loaders format; expected dict with 'train_loader' or data dict with tensors.")

    # helper to evaluate loss on a dataloader
    def eval_loss(dl, task_idx):
        model.eval()
        total_loss = 0.0
        total_n = 0
        with torch.no_grad():
            for xb, yb in dl:
                xb = xb.to(model_device)
                yb = yb.to(model_device)
                out = model(xb)
                # 1) 如果 model 返回 list/tuple，取当前任务的输出
                if isinstance(out, (list, tuple)):
                    out_task = out[task_idx]
                else:
                    out_task = out
                # 2) 最好做一次类型/shape 检查（用于调试，成功后可移除）
                # print(type(out_task), getattr(out_task, 'shape', None), out_task.device)
                loss = criterion(out_task, yb)
                total_loss += loss
                total_n += xb.size(0)
        return total_loss / max(1, total_n)

    # Only evaluate on the selected task's dataset
    loader = ensure_loader(data_loaders[task_idx] if isinstance(data_loaders, (list, tuple)) else data_loaders)

    # iterate directions and alpha grid
    for dir_idx, directions in enumerate(directions_list):
        for i, alpha in enumerate(alpha_values):
            perturbed_params = perturb_params(original_params, directions, alpha)

            # before apply: use a sample batch
            # xb0, yb0 = next(iter(loader))
            # xb0 = xb0.to(model_device)
            # with torch.no_grad():
            #     out_before = model(xb0)
            #     out_before = out_before[t] if isinstance(out_before,(list,tuple)) else out_before
            # # apply perturbed params
            set_model_params(model, perturbed_params)

            loss = eval_loss(loader, task_idx)
            loss_values[dir_idx, i] = loss.item() * 1e6
            print(f"dir {dir_idx} alpha: {alpha:.4f}, task {task_idx}, loss: {loss:.6f}")

        # restore original params before next direction
        set_model_params(model, original_params)
    return loss_values, alpha_values
            # for p_orig, p_new in zip(original_params, perturbed_params):
            #     param_diff += torch.norm((p_new - p_orig).float()).item()
            # print(f"alpha={alpha:.4f} param_diff_sum:{param_diff:.6f} out_diff_norm:{diff_norm:.6f}")
            # # optional: count different preds
            # pred_before = out_before.argmax(dim=1)
            # pred_after = out_after.argmax(dim=1)
            # print("changed preds:", (pred_before != pred_after).sum().item(), "/", pred_before.size(0))


            # set_model_params(model, perturbed_params)

            # loss = eval_loss(loader, t)
            # loss_values[i, t] = loss*1e6
            # print(f"alpha: {alpha:.4f}, dataset {t}, loss: {loss:.6f}")


    return loss_values, alpha_values

    
if __name__ == '__main__':
    # 确保保存结果的文件夹存在
    output_dir = 'loss_landscape_data'
    os.makedirs(output_dir, exist_ok=True)

    # Arguments
    args = get_args()
    # Ensure `sample` (num_directions) exists when not provided in argument file
    if not hasattr(args, 'sample'):
        args.sample = 5


    # Args -- Experiment 确认数据集
    if args.experiment == 's_cifar100':
        from dataloaders import s_cifar100 as dataloader
    elif args.experiment == 'r_cifar100':
        from dataloaders import r_cifar100 as dataloader
    elif args.experiment == 'r_cifar10_100':
        from dataloaders import r_cifar10_100 as dataloader
    elif args.experiment == 'omniglot':
        from dataloaders import omniglot as dataloader
    elif args.experiment == 'kvasir':
        from dataloaders import kvasir as dataloader
    elif args.experiment == 'r_imagenet10_100':
        from dataloaders import r_imagenet10_100 as dataloader
    elif args.experiment == 'r_imagenet32':
        from dataloaders import r_imagenet32 as dataloader
    elif args.experiment == 'cub_200':
        from dataloaders import cub_200 as dataloader

    # train_data, test_data, train_loader, test_loader = mydataset.dataset_get()
    # Load
    print('Load data...')
    data, taskcla, inputsize = dataloader.get(seed=args.seed, tasknum=args.tasknum) # num_task is provided by dataloader
    print('\nInput size =', inputsize, '\nTask info =', taskcla)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    task_num = len(taskcla)
    model = AGS_net.AGSNet_CNN(inputsize, taskcla).cuda()
    print(model)
    # criterion = nn.CrossEntropyLoss()
    # optimizer = optim.SGD(model.parameters(), lr=0.01)
    # 基目录和文件名（可通过 args 覆盖）
    base_dir = getattr(args, 'weight_dir', r'experiments\weight')
    filename = getattr(args, 'weight_pattern', '*.pth')

    # 查找所有匹配的文件路径
    pth_files = find_pth_files(base_dir, filename)
    if len(pth_files) == 0:
        print(f'No weight files found in {base_dir} matching {filename}')
    for weight_file in pth_files:
        print('process on:', weight_file)
        # Load checkpoint to target device to avoid device mismatch
        try:
            state = torch.load(weight_file, map_location=device)
        except Exception:
            # fallback to default load
            state = torch.load(weight_file)
        # support both raw state_dict and dict-wrapped checkpoints
        if isinstance(state, dict) and 'state_dict' in state:
            sd = state['state_dict']
        else:
            sd = state
        model.load_state_dict(sd)

        # def _identity(self, x):
        #     return x
        # # 把所有 TIA_Norm 的 forward 暂时替换为 identity
        # for m in model.modules():
        #     if m.__class__.__name__ == 'TIA_Norm':
        #         m.forward = types.MethodType(_identity, m)

        # Determine task index from filename: leading number encodes task id (0-based)
        import re
        base_fn = os.path.basename(weight_file)
        m = re.match(r"(\d+)", base_fn)
        if m:
            task_idx = int(m.group(1))
        else:
            task_idx = None

        # num_directions from args.sample (default 5)
        num_dirs = 10
        print(f"Using num_directions={num_dirs} for loss landscape visualization.")

        # Prepare output paths based on weight file folder name
        dir_name = os.path.basename(os.path.dirname(weight_file))

        # Determine method name: prefer CLI arg `args.method`, otherwise infer from filename or parent dir
        method = getattr(args, 'method', None)
        if method is None:
            fname_lower = base_fn.lower()
            dir_lower = dir_name.lower()
            method = None
            for mkey in ['bp', 'ewc', 'hnn']:
                if mkey in fname_lower or mkey in dir_lower:
                    method = mkey.upper() if mkey != 'hnn' else 'HNN'
                    break
            if method is None:
                method = 'unknown'

        safe_method = str(method)
        output_path = os.path.join(output_dir, f'{dir_name}_{safe_method}.xlsx')
        fig_path = os.path.join(output_dir, f'{dir_name}_{safe_method}_multi_dir.png')

        # If results already exist, read and plot directly
        if os.path.exists(output_path):
            try:
                print(f'Found existing results at {output_path}, loading for plotting.')
                df = pd.read_excel(output_path, index_col=0)
                alpha_values = df.index.values
                loss_values = df.values.T
                dir_count = loss_values.shape[0]

                plt.figure(figsize=(10,6))
                for d in range(dir_count):
                    plt.plot(alpha_values, loss_values[d, :], label=f'Dir_{d}')
                plt.xlabel('Alpha')
                plt.ylabel('Loss (scaled x1e6)')
                plt.ylim(0, 20000)
                plt.title(f'Loss vs Alpha (multiple directions) - {dir_name} (loaded)')
                plt.legend(fontsize='small', ncol=2)
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(fig_path)
                plt.close()
                print(f"Saved plot to {fig_path} (loaded data)")
            except Exception as e:
                print('Failed to load/plot existing results:', e)
            continue

        # Otherwise compute loss landscape and save
        loss_values, alpha_values = visualize_loss_landscape(model, data, alpha_range=3, steps=80, num_directions=num_dirs, task_idx=task_idx)

        # 保存为 Excel：每列为一个方向，index 为 alpha
        dir_count = loss_values.shape[0]
        df = pd.DataFrame(loss_values.T, columns=[f'Dir_{i}' for i in range(dir_count)])
        df.index = alpha_values
        df.index.name = 'Alpha'
        df.to_excel(output_path, index=True, float_format="%.6f")
        print(f"Saved loss values to {output_path}")

        # 绘制所有方向在同一张图上
        try:
            plt.figure(figsize=(10,6))
            for d in range(dir_count):
                plt.plot(alpha_values, loss_values[d, :], label=f'Dir_{d}')
            plt.xlabel('Alpha')
            plt.ylabel('Loss (scaled x1e6)')
            plt.ylim(0, 20000)
            plt.title(f'Loss vs Alpha (multiple directions) - {dir_name}')
            plt.legend(fontsize='small', ncol=2)
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(fig_path)
            plt.close()
            print(f"Saved plot to {fig_path}")
        except Exception as e:
            print('Failed to save plot:', e)
