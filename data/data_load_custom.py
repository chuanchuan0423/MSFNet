"""
自定义数据加载器 - 适配 Dataset 文件夹结构
支持一个训练集对应多个测试集
"""
import os
import torch
from PIL import Image
from torchvision.transforms import functional as F
from torch.utils.data import Dataset, DataLoader
from data import PairCompose, PairRandomCrop, PairRandomHorizontalFilp, PairToTensor


def train_dataloader_custom(dataroot, dataset_name, batch_size=8, num_workers=8, use_transform=True):
    """
    自定义训练数据加载器
    
    Args:
        dataroot: 数据集根目录 (例如: C:/Users/vineo/Desktop/Project/Dataset)
        dataset_name: 训练数据集名称 (例如: Rain13K)
        batch_size: 批大小
        num_workers: 数据加载线程数
        use_transform: 是否使用数据增强
    
    Returns:
        DataLoader
    """
    crop_size = 128
    transform = None
    if use_transform:
        transform = PairCompose([
            PairRandomCrop(crop_size),
            PairRandomHorizontalFilp(),
            PairToTensor()
        ])
    
    dataset_path = os.path.join(dataroot, 'train', dataset_name)
    
    dataloader = DataLoader(
        CustomDataset(dataset_path, transform=transform, is_test=False),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    return dataloader


def test_dataloader_custom(dataroot, dataset_name, batch_size=1, num_workers=0):
    """
    自定义测试数据加载器
    
    Args:
        dataroot: 数据集根目录
        dataset_name: 测试数据集名称 (例如: Rain100H, Rain100L, Test100, Test1200, Test2800)
        batch_size: 批大小
        num_workers: 数据加载线程数
    
    Returns:
        DataLoader
    """
    dataset_path = os.path.join(dataroot, 'test', dataset_name)
    
    dataloader = DataLoader(
        CustomDataset(dataset_path, transform=None, is_test=True),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    return dataloader


def valid_dataloader_custom(dataroot, dataset_name, batch_size=1, num_workers=0):
    """
    自定义验证数据加载器（与测试数据加载器相同）
    """
    return test_dataloader_custom(dataroot, dataset_name, batch_size, num_workers)


class CustomDataset(Dataset):
    """
    自定义数据集类
    
    数据集结构:
    dataset_path/
    ├── input/
    │   ├── 1.png
    │   ├── 2.png
    │   └── ...
    └── target/
        ├── 1.png
        ├── 2.png
        └── ...
    """
    def __init__(self, dataset_path, transform=None, is_test=False):
        self.dataset_path = dataset_path
        self.transform = transform
        self.is_test = is_test
        
        # 输入和目标文件夹
        self.input_dir = os.path.join(dataset_path, 'input')
        self.target_dir = os.path.join(dataset_path, 'target')
        
        # 获取所有输入文件
        self.input_files = sorted(os.listdir(self.input_dir))
        
        # 过滤掉非图片文件
        self.input_files = [f for f in self.input_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"加载数据集: {dataset_path}")
        print(f"  输入图片数量: {len(self.input_files)}")
    
    def __len__(self):
        return len(self.input_files)
    
    def __getitem__(self, idx):
        input_filename = self.input_files[idx]
        
        # 构建完整路径
        input_path = os.path.join(self.input_dir, input_filename)
        
        # 目标文件名可能与输入文件名相同或略有不同
        # 尝试多种可能的目标文件名
        target_filename = input_filename
        target_path = os.path.join(self.target_dir, target_filename)
        
        # 如果目标文件不存在，尝试其他可能的命名方式
        if not os.path.exists(target_path):
            # 尝试去掉可能的后缀（如 _rain, _hazy 等）
            base_name = os.path.splitext(input_filename)[0]
            ext = os.path.splitext(input_filename)[1]
            
            # 尝试不同的命名模式
            possible_names = [
                f"{base_name}{ext}",
                f"{base_name.split('_')[0]}{ext}",
                f"{base_name.replace('rain', '')}{ext}",
                f"{base_name.replace('hazy', '')}{ext}",
            ]
            
            for name in possible_names:
                test_path = os.path.join(self.target_dir, name)
                if os.path.exists(test_path):
                    target_path = test_path
                    break
        
        # 加载图片
        try:
            input_img = Image.open(input_path).convert('RGB')
            target_img = Image.open(target_path).convert('RGB')
        except Exception as e:
            print(f"Error loading images: {input_path}, {target_path}")
            raise e
        
        # 应用变换
        if self.transform:
            input_img, target_img = self.transform(input_img, target_img)
        else:
            input_img = F.to_tensor(input_img)
            target_img = F.to_tensor(target_img)
        
        if self.is_test:
            return input_img, target_img, input_filename
        return input_img, target_img
