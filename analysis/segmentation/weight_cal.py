import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from lib.PraNet_Res2Net import PraNet
from utils.dataloader_cl import get_loaders
import matplotlib.pyplot as plt
# 假设你有一个定义好的模型类 MyModel
# model = MyModel()
# 或者如果不需要加载特定的架构，可以直接加载参数

image_root = r'D:\PolypGen2021_MultiCenterData_v3'
gt_root = r'D:\PolypGen2021_MultiCenterData_v3' 
data_loaders = get_loaders(image_root, batchsize=32, trainsize=256,ratio_set=[1.0,0.,0.])
# total_step = len(_loader)

# ---- build models ----
# torch.cuda.set_device(0)  # set your gpu device
task_num = len(data_loaders)
model = PraNet(task_num= task_num).cuda()
print(model)
model_state_dict_1 = torch.load('snapshots_polyp_gen_1/PraNet_Res2Net/normal/PraNet-5-39.pth')
model_state_dict_2 = torch.load('snapshots_polyp_gen_1/PraNet_Res2Net/ewc_vo2/PraNet-5-39.pth')

# 遍历第一个模型的参数
for name, param1 in model_state_dict_1.items():
    # 检查是否在第二个模型中也有同名参数
    if name in model_state_dict_2:
        param2 = model_state_dict_2[name]

        # 计算均值和标准差
        mean1 = param1.mean().item()
        std1 = param1.std().item()
        mean2 = param2.mean().item()
        std2 = param2.std().item()

        print(f"Parameter: {name}")
        print(f"  Model 1 - Mean: {mean1}, Std Dev: {std1}")
        print(f"  Model 2 - Mean: {mean2}, Std Dev: {std2}")

        # 绘制直方图进行对比
        plt.figure(figsize=(10, 4))

        plt.subplot(1, 2, 1)
        plt.hist(param1.flatten().cpu().numpy(), bins=50, alpha=0.6, color='blue')
        plt.title(f"Model 1: {name}")
        plt.xlabel("Values")
        plt.ylabel("Frequency")

        plt.subplot(1, 2, 2)
        plt.hist(param2.flatten().cpu().numpy(), bins=50, alpha=0.6, color='orange')
        plt.title(f"Model 2: {name}")
        plt.xlabel("Values")
        plt.ylabel("Frequency")

        plt.suptitle(f"Distribution Comparison of {name}")
        plt.show()
    else:
        print(f"Parameter {name} not found in Model 2.")


print('end')
