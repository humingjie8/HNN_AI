import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
from lib.PraNet_Res2Net import PraNet
from utils.dataloader_cl import get_loaders
import glob
import cv2  # 需要导入 OpenCV 库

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


def denormalize(tensor):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor

def save_feature_map(model, approch,data_loader,t):
    model.eval()

    with torch.no_grad():
            total_step = len(data_loader)
            for i, pack in enumerate(data_loader, start=1):
                # ---- data prepare ----
                image, gts = pack
                image = image.cuda()
                gts = gts.cuda()

                # 初始化 feature_maps
                global feature_maps
                feature_maps = []

                # ---- forward ----
                lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2 = model(image)


                # 保存所有特征图为图片
                output_dir = f'./feature_map/{approch}/datA_{t}/image_{i}/'
                os.makedirs(output_dir, exist_ok=True)

                for idx, fmap in enumerate(feature_maps):
                    # 使用 OpenCV 进行颜色映射
                    res_colormap = cv2.applyColorMap((fmap * 255).astype(np.uint8), cv2.COLORMAP_TWILIGHT_SHIFTED)
                    res_colormap = cv2.cvtColor(res_colormap, cv2.COLOR_BGR2RGB)  # 将 BGR 转换为 RGB
                    res_image = Image.fromarray(res_colormap)
                    res_image.save(f"{output_dir}/feature_map_{idx + 1}.png")



                # 逆转预处理并保存原图
                image_np = image.squeeze().cpu().detach()  # 去除 batch 维度并转换为 numpy 数组
                image_np = denormalize(image_np,).permute(1, 2, 0).numpy()  # 逆转归一化并调整维度顺序
                image_np = (image_np * 255).astype(np.uint8)  # 恢复原始图像像素值
                image_np = Image.fromarray(image_np, mode='RGB')  # 指定为RGB模式

                # # 逆转尺寸调整
                # original_size = Image.open(filenames[j]).size  # 获取原始图像尺寸
                # image_np = image_np.resize(original_size, Image.BILINEAR)  # 调整回原始尺寸
                image_np.save(os.path.join(output_dir, f'original_{i}.png'))



if __name__ == '__main__':
    image_root = r'D:\PolypGen2021_MultiCenterData_v3'
    gt_root = r'D:\PolypGen2021_MultiCenterData_v3' 
    data_loaders = get_loaders(image_root, batchsize=1, trainsize=256,ratio_set=[1.0,0.,0.])
    # total_step = len(_loader)

    # ---- build models ----
    # torch.cuda.set_device(0)  # set your gpu device
    task_num = len(data_loaders)
    model = PraNet(task_num= task_num).cuda()
    print(model)
    model.eval()





    # 用于存储特征图
    feature_maps = []

    # 定义钩子函数
    def get_feature_map(module, input, output):
        feature_data = output.detach()
        
        feature_map = save_feature_map_as_image(feature_data)
        feature_maps.append(feature_map)


    # 保存特征图为图片
    def save_feature_map_as_image(feature_map):
        # 归一化特征图
        feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min())
        
        # 将所有通道的数据整合为一个特征图
        feature_map_np = feature_map[0].cpu().numpy()  # 转换为 NumPy 数组
        combined_feature_map = np.mean(feature_map_np, axis=0)
        
        return combined_feature_map
        


    hooks = []

    hook1 = model.resnet.layer2[2].register_forward_hook(get_feature_map)
    hooks.append(hook1)

    hook2 = model.resnet.layer3[2].register_forward_hook(get_feature_map)
    hooks.append(hook2)

    hook3 = model.resnet.layer4[2].register_forward_hook(get_feature_map)
    hooks.append(hook3)

    hook4 = model.rfb2_1.relu.register_forward_hook(get_feature_map)
    hooks.append(hook4)

    hook5 = model.rfb3_1.relu.register_forward_hook(get_feature_map)
    hooks.append(hook5)

    hook6 = model.rfb4_1.relu.register_forward_hook(get_feature_map)
    hooks.append(hook6)

    hook7 = model.agg1.conv5.register_forward_hook(get_feature_map)
    hooks.append(hook7)

    hook8 = model.ra3_conv4.bn.register_forward_hook(get_feature_map)
    hooks.append(hook8)

    hook9 = model.ra4_conv5.bn.register_forward_hook(get_feature_map)
    hooks.append(hook9)




    # 基目录和文件名
    base_dir = 'snapshots_polyp_gen_1/PraNet_Res2Net'
    filename = 'PraNet-5-39.pth'
    # 查找所有匹配的文件路径
    pth_files = find_pth_files(base_dir, filename)
    for weight_file in pth_files:
        print('process on:', weight_file)
        # 获取上一级文件夹路径
        parent_dir = os.path.dirname(weight_file)

        # 获取上一级文件夹的名称
        approch = os.path.basename(parent_dir)
        model.load_state_dict(torch.load(weight_file))

        for t, loaders in enumerate(data_loaders):
            data_loader = loaders['train_loader']
            save_feature_map(model,approch,data_loader,t)

    # 移除所有钩子
    for hook in hooks:
        hook.remove()


