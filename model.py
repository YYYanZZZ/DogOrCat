import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ChannelAttention(nn.Module):
    """通道注意力模块"""
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    """空间注意力模块"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return x * self.sigmoid(out)


class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class SEBlock(nn.Module):
    """Squeeze-and-Excitation注意力模块 - 轻量级通道注意力"""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class MultiScaleFeatureFusion(nn.Module):
    """多尺度特征融合模块 - 增强特征表示能力"""
    def __init__(self, in_channels):
        super(MultiScaleFeatureFusion, self).__init__()
        # 使用不同kernel size的卷积提取多尺度特征
        self.branch1 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=1)
        self.branch2 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=3, padding=1)
        self.branch3 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=5, padding=2)
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=1)
        )
        self.conv_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        out = torch.cat([branch1, branch2, branch3, branch4], dim=1)
        out = self.conv_out(out)
        out = self.bn(out)
        out = self.relu(out + x)  # 残差连接
        return out


class CatDogClassifier(nn.Module):
    """
    改进的CNN猫狗分类器
    使用ResNet作为backbone，结合CBAM注意力、SE注意力和多尺度特征融合
    保持轻量级设计，确保训练稳定性和高准确率
    """
    def __init__(self, num_classes=2, use_cbam=True, use_se=True, use_multiscale=True):
        super(CatDogClassifier, self).__init__()
        self.use_cbam = use_cbam
        self.use_se = use_se
        self.use_multiscale = use_multiscale
        
        # 使用ResNet18作为CNN backbone（移除最后的全连接层）
        # 兼容新旧版本的torchvision，确保加载预训练权重
        backbone = None
        try:
            # 新版本torchvision (>=0.13.0)
            backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            print("✓ ResNet18: 使用ImageNet预训练权重 (新版本API)")
        except (AttributeError, TypeError):
            try:
                # 旧版本torchvision (<0.13.0)
                backbone = models.resnet18(pretrained=True)
                print("✓ ResNet18: 使用ImageNet预训练权重 (旧版本API)")
            except Exception as e:
                print(f"⚠ ResNet18: 无法加载预训练权重: {e}")
                backbone = models.resnet18(pretrained=False)
                print("⚠ 警告: ResNet18使用随机初始化权重（性能会较差）")
        
        if backbone is None:
            backbone = models.resnet18(pretrained=False)
            print("⚠ 警告: ResNet18使用随机初始化权重")
        
        self.cnn_backbone = nn.Sequential(*list(backbone.children())[:-2])
        cnn_out_channels = 512
        
        # 添加CBAM注意力机制（通道+空间注意力）
        if use_cbam:
            self.cbam = CBAM(cnn_out_channels, reduction=16)
        
        # 添加SE注意力机制（轻量级通道注意力）
        if use_se:
            self.se = SEBlock(cnn_out_channels, reduction=16)
        
        # 多尺度特征融合
        if use_multiscale:
            self.multiscale_fusion = MultiScaleFeatureFusion(cnn_out_channels)
        
        # 全局平均池化和全局最大池化融合
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        
        # 分类头
        # 如果使用多尺度融合，输出维度仍然是cnn_out_channels
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(cnn_out_channels * 2, 512),  # avg和max池化拼接
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        # CNN特征提取
        x = self.cnn_backbone(x)  # [B, 512, H, W]
        
        # CBAM注意力（通道+空间）
        if self.use_cbam:
            x = self.cbam(x)
        
        # SE注意力（轻量级通道注意力，与CBAM互补）
        if self.use_se:
            x = self.se(x)
        
        # 多尺度特征融合
        if self.use_multiscale:
            x = self.multiscale_fusion(x)
        
        # 双池化策略：平均池化 + 最大池化
        avg_feat = self.avgpool(x).flatten(1)  # [B, 512]
        max_feat = self.maxpool(x).flatten(1)  # [B, 512]
        feat = torch.cat([avg_feat, max_feat], dim=1)  # [B, 1024]
        
        # 分类
        x = self.head(feat)
        return x


def create_model(num_classes=2, use_cbam=True, use_se=True, use_multiscale=True):
    """创建模型的便捷函数"""
    model = CatDogClassifier(
        num_classes=num_classes,
        use_cbam=use_cbam,
        use_se=use_se,
        use_multiscale=use_multiscale
    )
    return model

