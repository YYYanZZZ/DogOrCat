# 🐱🐶 猫狗分类识别系统

一个基于深度学习的猫狗图像分类系统，采用改进的CNN架构，结合注意力机制和多尺度特征融合技术，实现高精度的图像分类。

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 目录

- [项目简介](#项目简介)
- [功能特点](#功能特点)
- [模型架构](#模型架构)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [使用说明](#使用说明)
- [训练模型](#训练模型)
- [打包部署](#打包部署)
- [技术栈](#技术栈)

## 🎯 项目简介

本项目是一个完整的猫狗图像分类系统，包含：
- **模型训练**：支持完整的训练流程，包括数据加载、模型训练、验证和检查点保存
- **图形界面**：友好的GUI应用程序，支持图片选择和实时识别
- **命令行工具**：支持命令行批量预测
- **可打包部署**：可打包成独立的可执行文件，无需Python环境

## ✨ 功能特点

### 模型特点
- ✅ **改进的CNN架构**：基于ResNet18，结合多种注意力机制
- ✅ **CBAM注意力**：通道注意力 + 空间注意力，增强特征表示
- ✅ **SE注意力**：轻量级通道注意力，与CBAM互补
- ✅ **多尺度特征融合**：使用不同kernel size的卷积提取多尺度特征
- ✅ **双池化策略**：全局平均池化 + 全局最大池化
- ✅ **预训练权重**：使用ImageNet预训练的ResNet18，提升性能

### 应用特点
- 🎨 **友好界面**：简洁美观的图形用户界面
- 🖼️ **多格式支持**：支持JPG、PNG、BMP、GIF等常见图片格式
- 📊 **详细结果**：显示识别类别、置信度和详细概率分布
- 💻 **跨平台**：支持Windows、Linux、Mac
- 📦 **易于部署**：可打包成独立exe文件

## 🏗️ 模型架构

### 整体架构

```
输入图像 (224×224×3)
    ↓
┌─────────────────────────────────────┐
│ ResNet18 Backbone                   │
│ (ImageNet预训练权重)                │
│ 输出: [B, 512, H, W]               │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ CBAM注意力模块                      │
│ - 通道注意力 (Channel Attention)    │
│ - 空间注意力 (Spatial Attention)    │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ SE注意力模块                         │
│ - Squeeze-and-Excitation            │
│ - 轻量级通道注意力                  │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ 多尺度特征融合                       │
│ - 1×1, 3×3, 5×5卷积 + MaxPool      │
│ - 残差连接                          │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ 双池化策略                           │
│ - 全局平均池化 (Global AvgPool)     │
│ - 全局最大池化 (Global MaxPool)     │
│ 输出: [B, 1024]                    │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ 分类头                               │
│ - Dropout + FC(1024→512) + ReLU     │
│ - Dropout + FC(512→2)               │
└─────────────────────────────────────┘
    ↓
输出: [B, 2] (猫/狗分类logits)
```

### 核心模块

#### 1. CBAM注意力机制
- **通道注意力**：关注哪些特征通道更重要
- **空间注意力**：关注特征图的哪些位置更重要
- 顺序：先通道后空间，两者结合

#### 2. SE注意力模块
- 轻量级通道注意力机制
- 与CBAM的通道注意力形成互补
- 参数量少，计算效率高

#### 3. 多尺度特征融合
- 使用1×1、3×3、5×5卷积和MaxPool并行提取特征
- 捕获不同尺度的特征模式
- 残差连接保持梯度流

#### 4. 双池化策略
- 平均池化保留整体特征信息
- 最大池化保留显著特征信息
- 两者拼接增强特征表示

## 🚀 快速开始

### 环境要求

- Python 3.7+
- PyTorch 2.0+
- CUDA (可选，用于GPU加速)

### 安装依赖

```bash
# 克隆项目
git clone https://github.com/yourusername/CatOrDog.git
cd CatOrDog

# 安装依赖
pip install -r requirements.txt
```

### 数据集准备

数据集应按照以下结构组织：

```
dataset/
├── train/
│   ├── cat.0.jpg
│   ├── cat.1.jpg
│   ├── ...
│   ├── dog.0.jpg
│   ├── dog.1.jpg
│   └── ...
└── test1/
    └── ...
```

- 训练集应包含25000张图片（12500张猫 + 12500张狗）
- 图片命名格式：`cat.*.jpg` 和 `dog.*.jpg`

### 快速使用

#### 1. 使用图形界面（推荐）

```bash
# 确保模型文件存在
# checkpoints/best_model.pth

# 运行GUI程序
python app.py
```

#### 2. 使用命令行预测

```bash
# 预测单张图片
python predict.py test.jpg

# 指定模型路径
python predict.py test.jpg checkpoints/best_model.pth
```

## 📁 项目结构

```
CatOrDog/
├── app.py                  # GUI应用程序主文件
├── predict.py              # 预测模块（命令行工具）
├── model.py                # 模型定义
├── train.py                # 训练脚本
├── dataset_loader.py       # 数据加载器
├── requirements.txt        # 项目依赖
│
├── build_app.spec          # PyInstaller配置文件
├── build_app.bat           # Windows打包脚本
├── build_app.sh            # Linux/Mac打包脚本
│
├── dataset/                # 数据集目录
│   ├── train/             # 训练集
│   └── test1/             # 测试集
│
├── checkpoints/            # 模型检查点目录
│   ├── best_model.pth     # 最佳模型（推荐使用）
│   ├── final_model.pth    # 最终模型
│   └── checkpoint_epoch_*.pth  # 定期检查点
│
└── README.md               # 项目说明文档
```

## 📖 使用说明

### 训练模型

#### 基础训练

```bash
python train.py --data_dir dataset --batch_size 32 --epochs 50
```

#### 自定义参数训练

```bash
python train.py \
    --data_dir dataset \
    --batch_size 32 \
    --epochs 50 \
    --lr 0.001 \
    --img_size 224 \
    --save_dir checkpoints
```

#### 训练参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data_dir` | 数据集目录 | `dataset` |
| `--batch_size` | 批次大小 | `32` |
| `--epochs` | 训练轮数 | `50` |
| `--lr` | 学习率 | `0.001` |
| `--img_size` | 输入图像尺寸 | `224` |
| `--save_dir` | 模型保存目录 | `checkpoints` |
| `--resume` | 恢复训练的检查点路径 | `None` |
| `--use_cbam` | 使用CBAM注意力 | `True` |

#### 训练输出

训练过程中会生成：
- `checkpoints/best_model.pth` - 验证集上表现最好的模型 ⭐
- `checkpoints/final_model.pth` - 最后一个epoch的模型
- `checkpoints/checkpoint_epoch_X.pth` - 每10个epoch的检查点
- `checkpoints/training_history.png` - 训练历史曲线图
- `logs/tensorboard/` - TensorBoard日志文件

### 使用图形界面

1. **启动程序**
   ```bash
   python app.py
   ```

2. **选择图片**
   - 点击"📁 选择图片"按钮
   - 选择要识别的图片文件

3. **开始识别**
   - 点击"🔍 开始识别"按钮
   - 等待识别完成

4. **查看结果**
   - 右侧显示识别结果
   - 包括预测类别、置信度和详细概率

### 模型文件位置

程序会自动查找模型文件，按以下优先级：
1. `checkpoints/best_model.pth`
2. `best_model.pth`
3. 程序运行目录下的相关路径

如果找不到模型文件，程序会提示手动选择。

## 📦 打包部署

### Windows系统

#### 方法1: 使用打包脚本（推荐）

```bash
# 双击运行
build_app.bat

# 或命令行执行
build_app.bat
```

#### 方法2: 手动打包

```bash
# 安装PyInstaller
pip install pyinstaller

# 打包程序
pyinstaller --clean build_app.spec
```

打包完成后，可执行文件在 `dist/猫狗识别程序.exe`

### Linux/Mac系统

```bash
# 添加执行权限
chmod +x build_app.sh

# 运行打包脚本
./build_app.sh
```

### 分发程序

打包后的程序需要模型文件才能运行。请将以下文件一起分发：

1. **必须文件**：
   - `猫狗识别程序.exe` (或Linux/Mac的可执行文件)
   - `checkpoints/best_model.pth` (模型文件)

2. **推荐结构**：
   ```
   分发目录/
   ├── 猫狗识别程序.exe
   └── checkpoints/
       └── best_model.pth
   ```

## 🛠️ 技术栈

### 深度学习框架
- **PyTorch 2.0+** - 深度学习框架
- **torchvision** - 计算机视觉工具库

### 模型架构
- **ResNet18** - 特征提取backbone（ImageNet预训练）
- **CBAM** - Convolutional Block Attention Module
- **SE** - Squeeze-and-Excitation注意力
- **多尺度特征融合** - Inception风格的多分支结构

### 开发工具
- **tkinter** - GUI框架（Python内置）
- **PIL/Pillow** - 图像处理
- **PyInstaller** - 打包工具

### 训练工具
- **TensorBoard** - 训练可视化
- **tqdm** - 进度条显示

## 📊 性能指标

- **模型参数量**：约12-13M
- **准确率**：在猫狗分类数据集上可达到95%+的准确率
- **推理速度**：单张图片识别时间 < 100ms (GPU) / < 500ms (CPU)

## 🙏 致谢

- 感谢PyTorch团队提供的优秀深度学习框架
- 感谢ImageNet数据集提供的预训练权重
- 感谢所有开源社区的支持

## 📮 联系方式

如有问题或建议，欢迎提交Issue或Pull Request。

---

⭐ 如果这个项目对你有帮助，请给个Star支持一下！
