import numpy as np
from sklearn.manifold import TSNE

import matplotlib.pyplot as plt
import os
import torch
import numpy as np
import pandas as pd

# 对样本进行预处理并画图
def plot_embedding(data, label, title,perple):
	"""
	:param data:数据集
	:param label:样本标签
	:param title:图像标题
	:return:图像
	"""
	x_min, x_max = np.min(data, 0), np.max(data, 0)
	data = (data - x_min) / (x_max - x_min)		# 对数据进行归一化处理
	fig = plt.figure()		# 创建图形实例
	ax = plt.subplot(111)		# 创建子图
     
	# 遍历所有样本
	for i in range(data.shape[0]):
		# 在图中为每个数据点画出标签
		plt.text(data[i, 0], data[i, 1], str(label[i]),
				 fontdict={'weight': 'bold', 'size': 7})

	plt.xticks()		# 指定坐标的刻度
	plt.yticks()
	plt.title(title, fontsize=14)
	# 返回值
     
    # 创建 DataFrame 并保存为 CSV
	df = pd.DataFrame(data, columns=['x', 'y'])
	df['label'] = label  # 添加标签列
	csv_name = 't_SNE/' + str(perple) + '.csv'
	df.to_csv(csv_name, index=False)  # 保存到 CSV 文件，不包含行索引


# 加载数据
def get_data(folder_path):
    # 初始化存储权重数据和标签的列表
    data = []
    labels = []

    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        if filename.endswith('.pth'):
            file_path = os.path.join(folder_path, filename)
            # 加载权重文件
            weights = torch.load(file_path)
            
            # 提取指定层的权重
            if 'conv1.weight' in weights:  # 确保层名与模型中的名称匹配
                layer_weights = weights['conv1.weight'].cpu().detach().numpy()
                flattened_weights = layer_weights.flatten()
                data.append(flattened_weights)
                # 判断文件名是否包含 'emp'
                if 'emp' in filename:
                    labels.append('emp')  # 如果文件名包含 'emp'，使用 'emp' 作为标签
                else:
                    # 否则使用文件名的第一部分作为标签
                    primary_label = filename.split('_')[0]
                    labels.append(primary_label)

    # 将列表转换为numpy数组
    data = np.array(data)
    labels = np.array(labels)
    # 返回数据和标签
    return data, labels


# 设置文件夹路径
folder_path = 'result/2024-04-24-1'  # 替换为你的文件夹路径
perplexity = 10
for  i in range(20):
    perplexity += 10
    if perplexity > 200 :
        break

    """将3维数据降维2维"""
    
    # 4个3维的数据
    data,label= get_data(folder_path)

    # 嵌入空间的维度为2，即将数据降维成2维
    ts = TSNE(n_components=2,perplexity = perplexity,random_state=42)
    # 训练模型
    result = ts.fit_transform(data)
    # 打印结果
    print(result)


    # # 调用函数，绘制图像
    fig = plot_embedding(result, label, 't-SNE Embedding of digits',perple=perplexity)
    # 显示图像
    # plt.show()
    save_path = 't_SNE/' + str(perplexity) +'.png'
    plt.savefig(save_path)
