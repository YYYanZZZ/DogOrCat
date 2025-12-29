"""
猫狗识别预测脚本
加载训练好的模型对图片进行预测
"""
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
from model import create_model


class CatDogPredictor:
    """猫狗识别预测器"""
    
    def __init__(self, checkpoint_path='checkpoints/best_model.pth', device=None):
        """
        初始化预测器
        
        Args:
            checkpoint_path: 模型checkpoint路径
            device: 使用的设备 ('cuda' or 'cpu')，None为自动选择
        """
        # 设备选择
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"使用设备: {self.device}")
        
        # 创建模型
        self.model = create_model(num_classes=2, use_cbam=True, use_se=True, use_multiscale=True)
        self.model = self.model.to(self.device)
        self.model.eval()  # 设置为评估模式
        
        # 加载checkpoint
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # 兼容不同的checkpoint格式
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✓ 成功加载模型: {checkpoint_path}")
                if 'acc' in checkpoint:
                    print(f"  模型准确率: {checkpoint['acc']:.2f}%")
            else:
                self.model.load_state_dict(checkpoint)
                print(f"✓ 成功加载模型: {checkpoint_path}")
        else:
            raise FileNotFoundError(f"模型文件不存在: {checkpoint_path}")
        
        # 图像预处理（与训练时保持一致）
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.class_names = ['猫', '狗']
    
    def predict(self, image_path):
        """
        预测单张图片
        
        Args:
            image_path: 图片路径
            
        Returns:
            dict: 包含预测结果、类别、置信度等信息
        """
        # 加载图片
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            return {
                'success': False,
                'error': f'无法加载图片: {str(e)}'
            }
        
        # 预处理
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # 预测
        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = F.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = predicted.item()
            confidence_score = confidence.item()
            probabilities_list = probabilities[0].cpu().numpy().tolist()
        
        return {
            'success': True,
            'class': self.class_names[predicted_class],
            'class_id': predicted_class,
            'confidence': confidence_score,
            'probabilities': {
                '猫': probabilities_list[0],
                '狗': probabilities_list[1]
            }
        }
    
    def predict_batch(self, image_paths):
        """批量预测多张图片"""
        results = []
        for image_path in image_paths:
            result = self.predict(image_path)
            result['image_path'] = image_path
            results.append(result)
        return results


def main():
    """命令行测试"""
    import sys
    
    if len(sys.argv) < 2:
        print("使用方法: python predict.py <图片路径> [模型路径]")
        print("示例: python predict.py test.jpg checkpoints/best_model.pth")
        sys.exit(1)
    
    image_path = sys.argv[1]
    checkpoint_path = sys.argv[2] if len(sys.argv) > 2 else 'checkpoints/best_model.pth'
    
    # 创建预测器
    predictor = CatDogPredictor(checkpoint_path)
    
    # 预测
    result = predictor.predict(image_path)
    
    if result['success']:
        print(f"\n预测结果:")
        print(f"  类别: {result['class']}")
        print(f"  置信度: {result['confidence']*100:.2f}%")
        print(f"  详细概率:")
        print(f"    猫: {result['probabilities']['猫']*100:.2f}%")
        print(f"    狗: {result['probabilities']['狗']*100:.2f}%")
    else:
        print(f"错误: {result['error']}")


if __name__ == '__main__':
    main()

