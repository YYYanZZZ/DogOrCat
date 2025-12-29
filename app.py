"""
猫狗识别应用程序 - GUI界面
使用tkinter创建友好的图形界面
"""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import os
import sys
from predict import CatDogPredictor


class CatDogApp:
    """猫狗识别应用程序"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🐱🐶 猫狗识别程序")
        self.root.geometry("800x600")
        self.root.resizable(False, False)
        
        # 设置窗口图标（如果有的话）
        try:
            # self.root.iconbitmap('icon.ico')  # 可以添加图标文件
            pass
        except:
            pass
        
        # 初始化模型（延迟加载）
        self.predictor = None
        self.model_path = None
        
        # 当前显示的图片路径
        self.current_image_path = None
        
        # 创建界面
        self.create_widgets()
        
        # 尝试加载模型
        self.load_model()
    
    def create_widgets(self):
        """创建GUI组件"""
        # 标题
        title_frame = tk.Frame(self.root, bg='#4A90E2', height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(
            title_frame, 
            text="🐱🐶 猫狗识别程序",
            font=('Arial', 20, 'bold'),
            bg='#4A90E2',
            fg='white'
        )
        title_label.pack(pady=10)
        
        # 添加关于按钮（显示创作者信息）
        about_button = tk.Button(
            title_frame,
            text="ℹ️ 关于",
            command=self.show_about,
            font=('Arial', 9),
            bg='#4A90E2',
            fg='white',
            relief=tk.FLAT,
            bd=0,
            cursor='hand2',
            padx=8,
            pady=2
        )
        about_button.pack(side=tk.RIGHT, padx=10, pady=5)
        
        # 主容器
        main_frame = tk.Frame(self.root, bg='#F5F5F5')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # 左侧：图片显示区域
        left_frame = tk.Frame(main_frame, bg='white', relief=tk.RAISED, bd=2)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # 图片标签
        self.image_label = tk.Label(
            left_frame,
            text="点击'选择图片'按钮加载图片",
            bg='white',
            font=('Arial', 12),
            fg='gray'
        )
        self.image_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 按钮区域
        button_frame = tk.Frame(left_frame, bg='white')
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.select_button = tk.Button(
            button_frame,
            text="📁 选择图片",
            command=self.select_image,
            font=('Arial', 12),
            bg='#4A90E2',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=10,
            cursor='hand2'
        )
        self.select_button.pack(side=tk.LEFT, padx=5)
        
        self.predict_button = tk.Button(
            button_frame,
            text="🔍 开始识别",
            command=self.predict_image,
            font=('Arial', 12),
            bg='#50C878',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=10,
            cursor='hand2',
            state=tk.DISABLED
        )
        self.predict_button.pack(side=tk.LEFT, padx=5)
        
        # 右侧：结果显示区域
        right_frame = tk.Frame(main_frame, bg='white', relief=tk.RAISED, bd=2, width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        right_frame.pack_propagate(False)
        
        # 结果标题
        result_title = tk.Label(
            right_frame,
            text="识别结果",
            font=('Arial', 16, 'bold'),
            bg='white',
            fg='#333'
        )
        result_title.pack(pady=20)
        
        # 结果显示区域
        self.result_frame = tk.Frame(right_frame, bg='white')
        self.result_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # 初始提示
        self.result_label = tk.Label(
            self.result_frame,
            text="请先选择图片\n然后点击'开始识别'",
            font=('Arial', 12),
            bg='white',
            fg='gray',
            justify=tk.LEFT
        )
        self.result_label.pack(anchor=tk.W, pady=10)
        
        # 底部状态栏
        bottom_frame = tk.Frame(self.root, bg='#F5F5F5')
        bottom_frame.pack(fill=tk.X, side=tk.BOTTOM)
        
        # 模型状态
        status_frame = tk.Frame(bottom_frame, bg='#F5F5F5', height=30)
        status_frame.pack(fill=tk.X)
        status_frame.pack_propagate(False)
        
        self.status_label = tk.Label(
            status_frame,
            text="模型状态: 正在加载...",
            font=('Arial', 10),
            bg='#F5F5F5',
            fg='#666',
            anchor=tk.W
        )
        self.status_label.pack(side=tk.LEFT, padx=10, pady=5)
        
        # 创作者信息
        creator_frame = tk.Frame(bottom_frame, bg='#F5F5F5', height=25)
        creator_frame.pack(fill=tk.X)
        creator_frame.pack_propagate(False)
        
        creator_info = tk.Label(
            creator_frame,
            text="创作者: YYYanZZZ",
            font=('Arial', 9),
            bg='#F5F5F5',
            fg='#888',
            anchor=tk.CENTER
        )
        creator_info.pack(pady=3)
    
    def load_model(self):
        """加载模型"""
        # 尝试多个可能的模型路径
        possible_paths = [
            'checkpoints/best_model.pth',
            'best_model.pth',
            os.path.join(os.path.dirname(__file__), 'checkpoints', 'best_model.pth'),
            os.path.join(os.path.dirname(__file__), 'best_model.pth'),
        ]
        
        model_loaded = False
        for path in possible_paths:
            if os.path.exists(path):
                try:
                    self.predictor = CatDogPredictor(path)
                    self.model_path = path
                    self.status_label.config(text=f"模型状态: 已加载 ({os.path.basename(path)})")
                    model_loaded = True
                    break
                except Exception as e:
                    print(f"加载模型失败 {path}: {e}")
                    continue
        
        if not model_loaded:
            self.status_label.config(text="模型状态: 未找到模型文件！")
            messagebox.showwarning(
                "模型未找到",
                "未找到模型文件！\n\n请确保以下文件之一存在：\n"
                "- checkpoints/best_model.pth\n"
                "- best_model.pth\n\n"
                "或点击'选择模型'按钮手动选择。"
            )
            # 添加选择模型按钮
            self.select_model_button = tk.Button(
                self.status_label.master,
                text="选择模型",
                command=self.select_model,
                font=('Arial', 9),
                bg='#FF6B6B',
                fg='white',
                relief=tk.FLAT,
                padx=10,
                pady=2
            )
            self.select_model_button.pack(side=tk.RIGHT, padx=10, pady=2)
    
    def select_model(self):
        """手动选择模型文件"""
        model_path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[("PyTorch模型", "*.pth"), ("所有文件", "*.*")]
        )
        
        if model_path:
            try:
                self.predictor = CatDogPredictor(model_path)
                self.model_path = model_path
                self.status_label.config(text=f"模型状态: 已加载 ({os.path.basename(model_path)})")
                if hasattr(self, 'select_model_button'):
                    self.select_model_button.destroy()
                messagebox.showinfo("成功", "模型加载成功！")
            except Exception as e:
                messagebox.showerror("错误", f"加载模型失败：\n{str(e)}")
    
    def select_image(self):
        """选择图片"""
        image_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("JPEG文件", "*.jpg *.jpeg"),
                ("PNG文件", "*.png"),
                ("所有文件", "*.*")
            ]
        )
        
        if image_path:
            self.current_image_path = image_path
            self.display_image(image_path)
            self.predict_button.config(state=tk.NORMAL)
            # 清空之前的结果
            self.result_label.config(text="图片已加载\n点击'开始识别'进行识别", fg='gray')
    
    def display_image(self, image_path):
        """显示图片"""
        try:
            # 打开图片
            image = Image.open(image_path)
            
            # 计算缩放比例以适应显示区域
            label_width = self.image_label.winfo_width()
            label_height = self.image_label.winfo_height()
            
            if label_width <= 1 or label_height <= 1:
                # 如果标签还没有显示，使用默认大小
                label_width, label_height = 400, 400
            
            # 计算缩放比例
            image_width, image_height = image.size
            scale_w = label_width / image_width
            scale_h = label_height / image_height
            scale = min(scale_w, scale_h, 1.0)  # 不放大，只缩小
            
            new_width = int(image_width * scale)
            new_height = int(image_height * scale)
            
            # 调整大小
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # 转换为PhotoImage
            photo = ImageTk.PhotoImage(image)
            
            # 更新标签
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # 保持引用
            
        except Exception as e:
            messagebox.showerror("错误", f"无法显示图片：\n{str(e)}")
    
    def predict_image(self):
        """预测图片"""
        if not self.current_image_path:
            messagebox.showwarning("警告", "请先选择图片！")
            return
        
        if not self.predictor:
            messagebox.showerror("错误", "模型未加载！请先加载模型。")
            return
        
        try:
            # 显示加载中
            self.result_label.config(text="正在识别中...", fg='blue')
            self.root.update()
            
            # 预测
            result = self.predictor.predict(self.current_image_path)
            
            if result['success']:
                # 显示结果
                class_name = result['class']
                confidence = result['confidence'] * 100
                prob_cat = result['probabilities']['猫'] * 100
                prob_dog = result['probabilities']['狗'] * 100
                
                # 根据结果选择颜色
                if class_name == '猫':
                    emoji = "🐱"
                    color = '#FFB84D'
                else:
                    emoji = "🐶"
                    color = '#4A90E2'
                
                result_text = f"{emoji} 识别结果: {class_name}\n\n"
                result_text += f"置信度: {confidence:.2f}%\n\n"
                result_text += f"详细概率:\n"
                result_text += f"  猫: {prob_cat:.2f}%\n"
                result_text += f"  狗: {prob_dog:.2f}%"
                
                self.result_label.config(text=result_text, fg=color, font=('Arial', 12, 'bold'))
            else:
                self.result_label.config(text=f"识别失败:\n{result.get('error', '未知错误')}", fg='red')
                
        except Exception as e:
            messagebox.showerror("错误", f"预测失败：\n{str(e)}")
            self.result_label.config(text="识别出错", fg='red')
    
    def show_about(self):
        """显示关于对话框"""
        about_text = """猫狗识别程序

版本: 1.0

创作者信息:
  姓名: 曹正
  学号: 20234023
  班级: 成型2303

技术栈:
  • PyTorch - 深度学习框架
  • ResNet18 - 特征提取
  • CBAM + SE - 注意力机制
  • 多尺度特征融合

© 2024 猫狗识别项目"""
        
        messagebox.showinfo("关于", about_text)


def main():
    """主函数"""
    root = tk.Tk()
    app = CatDogApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()

