#change fig_weight_fisherv2.py
# adjust for agenet_cnn model that have linear1 layer
import numpy as np
import matplotlib.pyplot as plt
from arguments import get_args
import os
import torch
import pandas as pd

args = get_args()

def reorder_array(arr):
    # 获取数组形状和中心点
    h, w = arr.shape
    center = (h // 2, w // 2)

    # 创建索引数组
    indices = np.indices((h, w)).transpose(1, 2, 0).reshape(-1, 2)
    
    # 计算每个点到中心的距离
    distances = np.sqrt((indices[:, 0] - center[0]) ** 2 + (indices[:, 1] - center[1]) ** 2)

    # 根据数组值对索引排序（最大值最近中心）
    sorted_indices = indices[np.argsort(-arr.flatten())]

    # 创建一个新数组填充排序后的值
    new_arr = np.zeros_like(arr)
    for orig, new in zip(indices, sorted_indices):
        new_arr[new[0], new[1]] = arr[orig[0], orig[1]]

    return new_arr, sorted_indices

def apply_mapping(original, mapping):
    h, w = original.shape
    new_arr = np.zeros_like(original)
    indices = np.indices((h, w)).transpose(1, 2, 0).reshape(-1, 2)
    for orig, new in zip(indices, mapping):
        new_arr[new[0], new[1]] = original[orig[0], orig[1]]
    return new_arr


def extract_weights(directory, pattern):
    weights_dict = {}

    # 遍历目录中的所有文件
    for filename in os.listdir(directory):
        # 检查文件名是否符合特定模式
        if pattern in filename:
            # 获取文件的完整路径
            file_path = os.path.join(directory, filename)
            # 加载模型文件
            model = torch.load(file_path)
            # 提取fc层的权重
            if 'fc.weight' in model:
                weights = model['fc.weight'].cpu().numpy()  # 假设模型是以state_dict形式保存的
            else:
                # 如果模型是整个模型对象保存，可能需要使用不同的方`法来提取权重
                weights = model.fc.weight.data.numpy()

            # 使用文件名作为键，权重作为值保存到字典中
            weights_dict[filename] = weights

    return weights_dict

# 设置目录和模式
directory = 'experiments\hnn_5e6_20260112-050048_029_seed29\method_A'  # 确保这里是你的模型文件存放目录

pattern_weight = 'bestmodel_weight.pth'
model_weights_dict = extract_weights(directory, pattern_weight)


pattern_fisher = 'fisher.pth'
model_fisher_dict = extract_weights(directory, pattern_fisher)


for  i in range(len(model_weights_dict)) :
    if i >4:

        name_weight = str(i)+'_'+pattern_weight
        name_fisher = str(i)+'_'+pattern_fisher

        tensor1 = model_fisher_dict[name_fisher]
        tensor2 = (model_weights_dict[name_weight])

        # 将数组扁平化
        importance_flat = tensor1.flatten()
        change_flat = tensor2.flatten()
        # 计算变化量的绝对值，用于颜色映射
        change_flat_abs = np.abs(change_flat)
        print(importance_flat)

        # 将两个NumPy数组转换为pandas DataFrame
        df = pd.DataFrame({
            'weight_change': change_flat,
            'fisher': importance_flat,
            'abs_weight_change':change_flat_abs
        })

        # Calculate how much data to keep
        num_rows = len(df)
        num_to_keep = int(0.01 * num_rows)

        # Randomly select indices to keep
        indices_to_keep = np.random.choice(num_rows, num_to_keep, replace=False)

        # Filter DataFrame based on selected indices
        df_to_save = df.iloc[indices_to_keep]

        # 保存到CSV文件，假设文件名为 "output.csv"
        name_file = 'fig_data/'+str(i)+'fig.csv'
        df_to_save.to_csv(name_file, index=False)



        # 绘制散点图
        plt.figure(figsize=(10, 6))
        sc = plt.scatter(importance_flat, change_flat, c=change_flat_abs, cmap='cool', alpha=0.6)
        plt.colorbar(sc, label='Relative Change')  # 显示颜色条
        plt.xlabel('Parameter Importance')
        plt.ylabel('Relative Change')
        plt.title('Relationship between Parameter Importance and Change')
        plt.grid(True)
        # plt.show()

        # 假设我们使用50个簇
        # kmeans = KMeans(n_clusters=100, n_init=10)
        # kmeans.fit(tensor1)
        # fisher = kmeans.cluster_centers_

        # kmeans.fit(tensor2)
        # weight = kmeans.cluster_centers_

        # # 重新排列第一个数组
        # reordered_fisher, mapping = reorder_array(fisher)

        # # 使用相同映射重新排列第二个数组
        # reordered_weight = apply_mapping(weight, mapping)

        # np.savetxt("fisher.csv", fisher, delimiter=',')
        # np.savetxt("weight.csv", weight, delimiter=',')




        # # 创建一个图形和坐标轴
        # fig, ax = plt.subplots(figsize=(10, 10))
        # ax.set_aspect('auto')  # 'auto'将根据图形的尺寸自动调整长宽比

        # # 绘制tensor2的热力图
        # cax = ax.imshow(reordered_weight, cmap='hot', alpha=0.5)  # 使用热色调，并设置透明度
        # # fig.colorbar(cax, ax=ax, orientation='vertical', label='Tensor2 Values')


        # # 绘制tensor1的等高线图
        # levels = np.linspace(np.min(reordered_fisher), np.max(reordered_fisher), num=10)  # 等高线的级别
        # contour = ax.contour(reordered_fisher, levels, colors='black')  # 黑色等高线
        # ax.clabel(contour, colors='black', fmt='%2.2f')  # 标注等高线的数值

        # # 显示图形
        # plt.title('Overlay of Contour and Heatmap')
        # plt.tight_layout()
        # plt.show()
        plt.clf()

            # break

