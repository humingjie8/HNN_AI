#文件实现的功能是针对最新的任务模型在其的对应的子数据集中的不同扰动方向的损失表现。相较于V2版本，V3版本使用的多种方法的权重进行统一计算
# 控制随机扰动方向对于不同权重文件是相同的。
# v4 is adjusted 用于对应训练方法的改变 同时权重路径的存储也发生了改变。三种训练方法分别是BP, EWC, HNN，共同使用第零个任务的权重文件进行后续训练。
# 所以对应的计算中的权重文件的索引方法的代码也要变化，并且我们还确定了唯一的扰动方向应用于不同的训练方法获得的权重文件。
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
from arguments import get_args
import AGS_net
import linear_gpu as linear_gpu
from torch.utils.data import TensorDataset, DataLoader
import types
from utils import safe_load_checkpoint

def find_pth_files(base_dir, filename):
    """
    在 base_dir 下递归查找所有名为 `filename` 的文件，并按实验（实验目录的上一层）归并三种方法的路径。

    返回格式：
        {
            <experiment_name>: {
                'method_a': <path or None>,
                'method_b': <path or None>,
                'method_c': <path or None>
            },
            ...
        }

    识别规则：根据匹配文件的父目录名（例如 'method_A'）来判定属于哪种方法；匹配时不区分大小写。
    如果某个实验缺少某种方法，会把该方法值设为 None。

    Args:
        base_dir (str): 起始搜索目录
        filename (str): 要查找的文件名（精确匹配）
        method_names (iterable, optional): 可选方法名列表（小写），默认 ['method_a','method_b','method_c']

    Returns:
        dict: 按 experiment 分组的字典
    """
    # 默认方法名（小写）
    default_methods = ['method_a', 'method_b', 'method_c']

    search_pattern = os.path.join(base_dir, '**', filename)
    pth_files = glob.glob(search_pattern, recursive=True)

    grouped = {}
    for fp in pth_files:
        # 父目录为方法名（例如 .../experiment_X/method_A/9_bestmodel_weight.pth）
        method_dir = os.path.basename(os.path.dirname(fp))
        experiment_dir = os.path.basename(os.path.dirname(os.path.dirname(fp)))

        method_dir_l = method_dir.lower()

        # 匹配方法名（支持包含匹配，例如 'method_a' 会匹配 'method_A'）
        matched = None
        for m in default_methods:
            if m in method_dir_l:
                matched = m
                break

        # 如果父目录不在预期的方法集合中，跳过（保持安全）
        if matched is None:
            continue

        if experiment_dir not in grouped:
            grouped[experiment_dir] = {m: None for m in default_methods}

        # 若发现重复文件（同一实验同一方法多次匹配），保留第一个找到的路径
        if grouped[experiment_dir].get(matched) is None:
            grouped[experiment_dir][matched] = fp

    return grouped


def extract_seed_from_exp_name(exp_name):
    """从实验名中提取以 `_seedN` 格式给出的 seed（返回 int 或 None）。

    例: 'hnn_5e6_20260112-015830_001_seed1' -> 1
    """
    import re
    if not isinstance(exp_name, str):
        return None
    m = re.search(r'_seed(\d+)', exp_name)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    return None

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

def visualize_loss_landscape(model, data_loaders, alpha_range, steps, device='cuda', batch_size=256, use_split='train', criterion=None, directions=None):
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


    # Use externally provided directions if available (so different weight files can share the same directions).
    if directions is None:
        directions = [generate_random_direction(model) for _ in range(1)]
    else:
        # Ensure tensors are on the same device as the model
        # expected format: directions -> list of direction-sets, each direction-set is a list of tensors aligned with model.parameters()
        new_dirs = []
        for dir_set in directions:
            new_dir_set = [d.to(model_device) for d in dir_set]
            new_dirs.append(new_dir_set)
        directions = new_dirs


    num_datasets = len(data_loaders)
    alpha_values = np.linspace(-alpha_range, alpha_range, steps)
    loss_values = np.zeros((steps, num_datasets), dtype=float)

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
                # 2) 计算 batch loss（按样本求和以便最后按样本平均）
                loss = criterion(out_task, yb)
                b = xb.size(0)
                # loss is batch-averaged by default, multiply by batch size to get sum over samples
                total_loss += float(loss) * b
                total_n += b

        if total_n == 0:
            return 0.0
        return total_loss / float(total_n)

    # iterate datasets and alpha grid
    for t, loaders in enumerate(data_loaders):
        if t > 10:
            break
        loader = ensure_loader(loaders)
        for i, alpha in enumerate(alpha_values):
            perturbed_params = perturb_params(original_params, directions, alpha)

            # before apply: use a sample batch
            # xb0, yb0 = next(iter(loader))
            # xb0 = xb0.to(model_device)
            # with torch.no_grad():
            #     out_before = model(xb0)
            #     out_before = out_before[t] if isinstance(out_before,(list,tuple)) else out_before
            # # apply perturbed params
            # set_model_params(model, perturbed_params)
            # with torch.no_grad():
            #     out_after = model(xb0)
            #     out_after = out_after[t] if isinstance(out_after,(list,tuple)) else out_after
            # # prints
            # diff_norm = torch.norm((out_after - out_before).float()).item()
            # param_diff = 0.0
            # for p_orig, p_new in zip(original_params, perturbed_params):
            #     param_diff += torch.norm((p_new - p_orig).float()).item()
            # print(f"alpha={alpha:.4f} param_diff_sum:{param_diff:.6f} out_diff_norm:{diff_norm:.6f}")
            # # optional: count different preds
            # pred_before = out_before.argmax(dim=1)
            # pred_after = out_after.argmax(dim=1)
            # print("changed preds:", (pred_before != pred_after).sum().item(), "/", pred_before.size(0))


            set_model_params(model, perturbed_params)

            loss = eval_loss(loader, t)
            loss_values[i, t] = float(loss) * 1.000  # scale for visibility
            print(f"alpha: {alpha:.4f}, dataset {t}, loss: {loss:.6f}")


    return loss_values, alpha_values

    
if __name__ == '__main__':
    # 确保保存结果的文件夹存在
    output_dir = 'loss_landscape_data'
    os.makedirs(output_dir, exist_ok=True)

    # Arguments
    args = get_args()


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

    # 基目录和文件名
    base_dir = r'experiments\hnn_5e6_20260112-054202_034_seed43'
    filename = '9_bestmodel_weight.pth'


    # 查找所有匹配的文件路径并按实验/方法归并
    grouped = find_pth_files(base_dir, filename)
    print(f"Found {len(grouped)} experiments with matching files.")
    print(grouped)



    for exp_name, methods in grouped.items():
        print('Processing experiment:', exp_name)
        runs_root = os.path.join('loss_landscape_runs', exp_name)
        os.makedirs(runs_root, exist_ok=True)

        repeats = int(getattr(args, 'repeats', 10))
        # 优先从 exp_name 提取 seed（格式: ..._seedN）；若不存在则回退到 args.seed
        extracted = extract_seed_from_exp_name(exp_name)
        if extracted is not None:
            seed_base = int(extracted)
        else:
            seed_base = int(getattr(args, 'seed', 0) or 0)

        force_rerun = bool(getattr(args, 'force_rerun', False))

        data, taskcla , inputsize = dataloader.get(seed=seed_base, tasknum=args.tasknum)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        task_num = len(taskcla)
        model = AGS_net.AGSNet_CNN(inputsize, taskcla).cuda()

        for r in range(repeats):
            run_dir = os.path.join(runs_root, f'run_{r}')
            if os.path.exists(run_dir) and not force_rerun:
                print(f'  run exists, skipping: {run_dir}')
                continue
            os.makedirs(run_dir, exist_ok=True)

            # set seed and generate shared directions for this run
            seed = seed_base + r
            try:
                torch.manual_seed(seed)
                model_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model.to(model_device)
                gm = generate_random_direction(model)
                directions_master = [[d.to(model_device) for d in gm]]
            except Exception as e:
                print(f'  failed to generate directions for {exp_name} run {r}: {e}')
                directions_master = None

            metrics = []
            for method_key, weight_path in methods.items():
                if weight_path is None:
                    print(f"  skip {method_key}: no file found")
                    metrics.append({
                        'method': method_key,
                        'seed': seed,
                        'weight_path': None,
                        'mean_loss': None,
                        'auc_loss': None,
                        'max_loss': None,
                        'error': 'missing file'
                    })
                    continue

                print(f"  run {r} process on: {weight_path} ({method_key})")

                # load weights
                try:
                    # state = torch.load(weight_path)
                    # if isinstance(state, dict) and 'state_dict' in state:
                    #     state = state['state_dict']
                    # model.load_state_dict(state)
                    summary = safe_load_checkpoint(model, weight_path, head_prefix='last')
                except Exception as e:
                    print(f"  failed to load {weight_path}: {e}")
                    metrics.append({
                        'method': method_key,
                        'seed': seed,
                        'weight_path': weight_path,
                        'mean_loss': None,
                        'auc_loss': None,
                        'max_loss': None,
                        'error': str(e)
                    })
                    continue

                # compute loss landscape
                try:
                    loss_values, alpha_values = visualize_loss_landscape(model, data, alpha_range=5, steps=80, directions=directions_master)
                except Exception as e:
                    print(f"  failed to compute loss landscape for {method_key}: {e}")
                    metrics.append({
                        'method': method_key,
                        'seed': seed,
                        'weight_path': weight_path,
                        'mean_loss': None,
                        'auc_loss': None,
                        'max_loss': None,
                        'error': str(e)
                    })
                    continue

                # save per-method results into run_dir
                try:
                    loss_values = np.asarray(loss_values)
                    # try to make DataFrame with index alpha_values and loaders as columns
                    if loss_values.ndim == 2:
                        if loss_values.shape[0] == len(alpha_values) and loss_values.shape[1] == len(taskcla):
                            df = pd.DataFrame(loss_values, index=alpha_values, columns=[f'Loader_{i}' for i in range(len(taskcla))])
                        elif loss_values.shape[1] == len(alpha_values) and loss_values.shape[0] == len(taskcla):
                            df = pd.DataFrame(loss_values.T, index=alpha_values, columns=[f'Loader_{i}' for i in range(len(taskcla))])
                        else:
                            # fallback: create df with numeric column names
                            cols = [f'Loader_{i}' for i in range(loss_values.shape[1])]
                            df = pd.DataFrame(loss_values, index=alpha_values, columns=cols)
                    else:
                        raise ValueError('loss_values must be 2D')

                    loss_xlsx = os.path.join(run_dir, f"{method_key}_loss_values.xlsx")
                    df.index.name = 'Alpha'
                    df.to_excel(loss_xlsx, index=True, float_format="%.6f")
                except Exception as e:
                    print(f"  Failed to save loss excel for {method_key}: {e}")

                # plot and save
                try:
                    fig_path = os.path.join(run_dir, f"{method_key}_plot.png")
                    plt.figure(figsize=(8,6))
                    nplot = min(df.shape[1], 11)
                    for i in range(nplot):
                        plt.plot(alpha_values, df.iloc[:, i], label=f'Loader_{i}')
                    plt.xlabel('Alpha')
                    plt.ylabel('Loss')
                    plt.ylim(0, 5)
                    plt.title(f'Loss vs Alpha - {exp_name} run_{r} {method_key}')
                    plt.legend(fontsize='small', ncol=2)
                    plt.grid(True)
                    plt.tight_layout()
                    plt.savefig(fig_path)
                    plt.close()
                    plt.clf()
                except Exception as e:
                    print(f'  Failed to save plot for {method_key}:', e)

                # compute metrics
                try:
                    mean_loss = float(np.mean(loss_values))
                    auc_loss = float(np.trapz(np.mean(loss_values, axis=1), x=alpha_values))
                    max_loss = float(np.max(loss_values))
                except Exception:
                    mean_loss = None
                    auc_loss = None
                    max_loss = None

                metrics.append({
                    'method': method_key,
                    'seed': seed,
                    'weight_path': weight_path,
                    'mean_loss': mean_loss,
                    'auc_loss': auc_loss,
                    'max_loss': max_loss,
                    'error': None
                })

            # save metrics summary for this run
            try:
                metrics_df = pd.DataFrame(metrics)
                metrics_path = os.path.join(run_dir, 'metrics_summary.xlsx')
                metrics_df.to_excel(metrics_path, index=False)
                print(f'  Saved run metrics to {metrics_path}')
            except Exception as e:
                print(f'  Failed to save metrics for run {r}:', e)

