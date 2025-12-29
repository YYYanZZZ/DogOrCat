import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import random


class CatDogDataset(Dataset):
    """猫狗分类数据集类"""
    
    def __init__(self, data_dir, transform=None, split='train', train_ratio=0.8):
        """
        Args:
            data_dir: 数据集根目录
            transform: 数据增强变换
            split: 'train' 或 'val'
            train_ratio: 训练集比例
        """
        self.data_dir = os.path.join(data_dir, 'train')
        self.transform = transform
        self.split = split
        
        # 获取所有文件路径和标签
        self.image_paths = []
        self.labels = []
        
        files = os.listdir(self.data_dir)
        random.seed(42)  # 固定随机种子以确保可重复性
        random.shuffle(files)
        
        # 根据文件名提取标签：cat.*.jpg -> 0, dog.*.jpg -> 1
        for filename in files:
            if filename.endswith('.jpg'):
                label = 0 if filename.startswith('cat.') else 1
                filepath = os.path.join(self.data_dir, filename)
                self.image_paths.append(filepath)
                self.labels.append(label)
        
        # 划分训练集和验证集
        total = len(self.image_paths)
        split_idx = int(total * train_ratio)
        
        if split == 'train':
            self.image_paths = self.image_paths[:split_idx]
            self.labels = self.labels[:split_idx]
        else:
            self.image_paths = self.image_paths[split_idx:]
            self.labels = self.labels[split_idx:]
        
        print(f"{split} set: {len(self.image_paths)} images")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # 加载图片
        image = Image.open(img_path).convert('RGB')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_data_loaders(data_dir, batch_size=32, img_size=224, train_ratio=0.8):
    """获取训练和验证数据加载器"""
    
    # 数据增强：训练集使用更强的增强，验证集只进行归一化
    train_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])  # ImageNet预训练权重归一化
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 创建数据集
    train_dataset = CatDogDataset(data_dir, transform=train_transform, 
                                   split='train', train_ratio=train_ratio)
    val_dataset = CatDogDataset(data_dir, transform=val_transform, 
                                 split='val', train_ratio=train_ratio)
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=4, pin_memory=True)
    
    return train_loader, val_loader



