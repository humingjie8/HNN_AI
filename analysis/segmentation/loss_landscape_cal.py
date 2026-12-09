import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from utils.dataloader_cl import get_loaders
from lib.PraNet_Res2Net import PraNet
import torch.nn.functional as F
import glob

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


def structure_loss(pred, mask):
#   这段代码定义了一个名为 structure_loss 的函数，用于计算结构损失（structure loss），通常用于图像分割任务中的损失函数。该函数的输入是预测值 pred 和真实的分割掩码 mask。
    # 计算权重
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    
    # 计算加权二元交叉熵损失
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    # 将预测值通过sigmoid激活函数
    pred = torch.sigmoid(pred)
    
    # 计算加权的交集
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    
    # 计算加权的并集
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    
    # 计算加权的IOU损失
    wiou = 1 - (inter + 1) / (union - inter + 1)
    
    # 返回加权二元交叉熵损失和加权IOU损失的平均值
    return (wbce + wiou).mean()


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


def get_loss(model, data_loader,t):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
            total_step = len(data_loader)
            for i, pack in enumerate(data_loader, start=1):
                # ---- data prepare ----
                images, gts = pack
                images = images.cuda()
                gts = gts.cuda()

                # ---- forward ----
                lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2 = model(images)

                loss = structure_loss(lateral_map_2[t], gts)
                total_loss += loss.item()
    return total_loss / len(data_loader)


def set_model_params(model, params):
    with torch.no_grad():
        for p, new_p in zip(model.parameters(), params):
            p.copy_(new_p)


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


def visualize_loss_landscape(model, data_loaders, alpha_range, steps):
    # Generate random directions
    directions = [generate_random_direction(model) for _ in range(1)]
    
    # Get original model parameters
    original_params = [param.clone() for param in model.parameters()]

    num_datasets = len(data_loaders)    
    alpha_values = np.linspace(-alpha_range, alpha_range, steps)
    loss_values = np.zeros((steps,num_datasets))

    for t, loaders in enumerate(data_loaders):
        data_loader = loaders['train_loader']

        for i, alpha in enumerate(alpha_values):
            # Perturb model parameters
            perturbed_params = perturb_params(original_params, directions, alpha)
            set_model_params(model, perturbed_params)
            
            # Calculate loss
            loss = get_loss(model,data_loader,t)
            loss_values[i, t] = loss
            
            print(f"alpha: {alpha:.2f}, loss: {loss:.4f}")
    
    # Restore original model parameters
    set_model_params(model, original_params)

    return loss_values ,alpha_values
    
if __name__ == '__main__':
    # 确保保存结果的文件夹存在
    output_dir = 'loss_landscape_data'
    os.makedirs(output_dir, exist_ok=True)

    # 假设我们有一个data_loader
    # 这里可以根据实际数据加载器替换
    image_root = r'D:\PolypGen2021_MultiCenterData_v3'
    gt_root = r'D:\PolypGen2021_MultiCenterData_v3' 
    data_loaders = get_loaders(image_root, batchsize=512, trainsize=256,ratio_set=[1.0,0.,0.])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    task_num = len(data_loaders)
    model = PraNet(task_num= task_num).cuda()
    print(model)
    # criterion = nn.CrossEntropyLoss()
    # optimizer = optim.SGD(model.parameters(), lr=0.01)
    # 基目录和文件名
    base_dir = 'snapshots_polyp_gen_1/PraNet_Res2Net'
    filename = 'PraNet-5-39.pth'

    # 查找所有匹配的文件路径
    pth_files = find_pth_files(base_dir, filename)
    for weight_file in pth_files:
        print('process on:', weight_file)
        model.load_state_dict(torch.load(weight_file))
        # 可视化损失景观
        loss_values, alpha_values = visualize_loss_landscape(model, data_loaders,  alpha_range=1.5,  steps=80)

        # 将loss_values保存为Excel表格
        df = pd.DataFrame(loss_values, columns=[f'Loader_{i}' for i in range(len(data_loaders))])
        df.index = alpha_values
        df.index.name = 'Alpha'

        # 生成保存文件的路径
        # 获取文件所在文件夹的名称作为文件名
        dir_name = os.path.basename(os.path.dirname(weight_file))
        output_path = os.path.join(output_dir, f'{dir_name}.xlsx')

        
        df.to_excel(output_path, index=True)
        
        print(f"Saved loss values to {output_path}")
