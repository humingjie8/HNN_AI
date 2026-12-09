import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

class FeatureExtractor:
    def __init__(self, model_name='resnet50', device='auto'):
        """
        初始化特征提取器
        
        Args:
            model_name (str): 预训练模型名称，可选 'resnet50', 'vgg16', 'inception_v3' 等
            device (str): 运行设备，'auto' 自动选择，'cuda' 或 'cpu'
        """
        self.model_name = model_name
        self.device = self._setup_device(device)
        self.model = None
        self.preprocess = None
        self.feature_dim = None
        
        self._load_model()
        self._setup_preprocessing()
    
    def _setup_device(self, device):
        """设置运行设备"""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            return torch.device(device)
    
    def _load_model(self):
        """加载预训练模型并修改最后一层"""
        # 加载预训练模型
        if self.model_name == 'resnet50':
            model = models.resnet50(pretrained=True)
            # 移除最后的全连接层，获取倒数第二层的输出
            self.model = nn.Sequential(*list(model.children())[:-1])
            self.feature_dim = 2048  # ResNet50倒数第二层的输出维度
            
        elif self.model_name == 'vgg16':
            model = models.vgg16(pretrained=True)
            # 移除最后的分类层
            self.model = nn.Sequential(*list(model.features), 
                                     nn.AdaptiveAvgPool2d((7, 7)),
                                     nn.Flatten())
            self.feature_dim = 25088  # VGG16倒数第二层的输出维度
            
        elif self.model_name == 'inception_v3':
            model = models.inception_v3(pretrained=True)
            # 移除最后的全连接层
            self.model = nn.Sequential(model, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
            self.feature_dim = 2048  # Inception v3倒数第二层的输出维度
            
        else:
            raise ValueError(f"不支持的模型: {self.model_name}")
        
        # 设置为评估模式并转移到设备
        self.model.eval()
        self.model.to(self.device)
    
    def _setup_preprocessing(self):
        """设置图像预处理流程"""
        if self.model_name == 'inception_v3':
            # Inception v3需要特定的输入尺寸
            self.preprocess = transforms.Compose([
                transforms.Resize(299),
                transforms.CenterCrop(299),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            # 标准预处理
            self.preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def extract_features(self, image_array):
        """
        从三通道图像中提取特征
        
        Args:
            image_array (np.ndarray): 输入图像数组，形状为 (H, W, 3) 或 (3, H, W)
        
        Returns:
            np.ndarray: 特征向量，形状为 (feature_dim,)
        """
        # 转换图像格式
        if isinstance(image_array, np.ndarray):
            # 确保通道在最后 (H, W, 3)
            if image_array.shape[0] == 3:
                image_array = image_array.transpose(1, 2, 0)
            
            # 转换为PIL图像
            image = Image.fromarray(np.uint8(image_array))
        else:
            raise TypeError("输入必须是numpy数组")
        
        # 预处理
        input_tensor = self.preprocess(image).unsqueeze(0)  # 添加batch维度
        input_tensor = input_tensor.to(self.device)
        
        # 提取特征
        with torch.no_grad():
            features = self.model(input_tensor)
        
        # 转换为numpy数组并展平
        features = features.cpu().numpy().flatten()
        
        return features
    
    def extract_features_batch(self, image_arrays):
        """
        批量提取特征
        
        Args:
            image_arrays (list): 图像数组列表
            
        Returns:
            np.ndarray: 特征矩阵，形状为 (batch_size, feature_dim)
        """
        features_list = []
        for img_array in image_arrays:
            features = self.extract_features(img_array)
            features_list.append(features)
        
        return np.array(features_list)
    
    def get_feature_dimension(self):
        """返回特征维度"""
        return self.feature_dim
    
    def get_model_info(self):
        """返回模型信息"""
        return {
            'model_name': self.model_name,
            'device': str(self.device),
            'feature_dim': self.feature_dim
        }


def extract_features_from_npy_folder(folder_path, model_name='resnet50'):
    """
    提取文件夹下所有.npy文件的特征并保存为total_feature.npy
    """
    extractor = FeatureExtractor(model_name=model_name)
    npy_files = [f for f in os.listdir(folder_path) if f.endswith('.npy')]
    
    all_features = []
    for npy_file in npy_files:
        file_path = os.path.join(folder_path, npy_file)
        image_array = np.load(file_path)
        features = extractor.extract_features(image_array)
        all_features.append(features)
        print(f"Processed: {npy_file}")
    
    output_path = os.path.join(folder_path, 'total_feature.npy')
    np.save(output_path, np.array(all_features))
    print(f"Features saved to: {output_path}")


# 使用示例
if __name__ == "__main__":
    folder_path = ''  # 替换为你的.npy文件夹路径
    extract_features_from_npy_folder(folder_path, model_name='resnet50')