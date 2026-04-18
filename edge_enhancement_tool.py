import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

class EdgeEnhancementTool:
    def __init__(self, root):
        self.root = root
        self.root.title("图像边缘增强工具")
        self.root.geometry("1200x700")
        
        # 存储图像数据
        self.original_image = None  # 原始图像
        self.current_image = None   # 当前显示的图像
        self.edges_image = None     # 检测到的边缘图像
        self.image_path = None
        
        # 存储不同画布的图像引用，防止被垃圾回收
        self.tk_images = {}
        
        # 创建GUI界面
        self.create_widgets()
        
    def create_widgets(self):
        # 顶部控制栏
        control_frame = tk.Frame(self.root, padx=10, pady=10)
        control_frame.pack(fill=tk.X)
        
        # 加载图像按钮
        load_btn = tk.Button(control_frame, text="加载图像", command=self.load_image, width=15)
        load_btn.pack(side=tk.LEFT, padx=5)
        
        # 算法选择
        tk.Label(control_frame, text="边缘检测算法:").pack(side=tk.LEFT, padx=5)
        self.algorithm_var = tk.StringVar(value="sobel")
        sobel_radio = tk.Radiobutton(control_frame, text="Sobel", variable=self.algorithm_var, value="sobel")
        sobel_radio.pack(side=tk.LEFT, padx=5)
        canny_radio = tk.Radiobutton(control_frame, text="Canny", variable=self.algorithm_var, value="canny")
        canny_radio.pack(side=tk.LEFT, padx=5)
        
        # 参数设置区域
        param_frame = tk.Frame(self.root, padx=10, pady=5)
        param_frame.pack(fill=tk.X)
        
        # Sobel参数
        tk.Label(param_frame, text="Sobel参数 - 内核大小:").pack(side=tk.LEFT, padx=5)
        self.sobel_ksize_var = tk.StringVar(value="3")
        sobel_ksize_combo = ttk.Combobox(param_frame, textvariable=self.sobel_ksize_var, 
                                           values=["1", "3", "5", "7"], width=5, state="readonly")
        sobel_ksize_combo.pack(side=tk.LEFT, padx=5)
        
        tk.Label(param_frame, text="比例因子:").pack(side=tk.LEFT, padx=5)
        self.sobel_scale_var = tk.DoubleVar(value=4.0)
        sobel_scale_spin = tk.Spinbox(param_frame, from_=1.0, to=10.0, increment=0.5,
                                       textvariable=self.sobel_scale_var, width=8)
        sobel_scale_spin.pack(side=tk.LEFT, padx=5)
        
        # Canny参数
        tk.Label(param_frame, text="  Canny参数 - 低阈值:").pack(side=tk.LEFT, padx=5)
        self.canny_low_var = tk.IntVar(value=50)
        canny_low_spin = tk.Spinbox(param_frame, from_=0, to=255, increment=5,
                                     textvariable=self.canny_low_var, width=5)
        canny_low_spin.pack(side=tk.LEFT, padx=5)
        
        tk.Label(param_frame, text="高阈值:").pack(side=tk.LEFT, padx=5)
        self.canny_high_var = tk.IntVar(value=150)
        canny_high_spin = tk.Spinbox(param_frame, from_=0, to=255, increment=5,
                                      textvariable=self.canny_high_var, width=5)
        canny_high_spin.pack(side=tk.LEFT, padx=5)
        
        # 边缘检测按钮
        detect_btn = tk.Button(param_frame, text="检测边缘", command=self.detect_edges, width=12)
        detect_btn.pack(side=tk.LEFT, padx=20)
        
        # 图像显示区域
        image_frame = tk.Frame(self.root, padx=10, pady=10)
        image_frame.pack(fill=tk.BOTH, expand=True)
        
        # 左侧显示原始/增强图像
        left_frame = tk.Frame(image_frame, bd=2, relief=tk.SUNKEN)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        tk.Label(left_frame, text="原始/增强图像", font=("Arial", 12, "bold")).pack(pady=5)
        self.left_canvas = tk.Canvas(left_frame, bg="gray")
        self.left_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 右侧显示边缘图像
        right_frame = tk.Frame(image_frame, bd=2, relief=tk.SUNKEN)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        tk.Label(right_frame, text="检测到的边缘", font=("Arial", 12, "bold")).pack(pady=5)
        self.right_canvas = tk.Canvas(right_frame, bg="gray")
        self.right_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 底部按钮栏
        bottom_frame = tk.Frame(self.root, padx=10, pady=10)
        bottom_frame.pack(fill=tk.X)
        
        enhance_btn = tk.Button(bottom_frame, text="增强", command=self.enhance_image, width=15)
        enhance_btn.pack(side=tk.LEFT, padx=20)
        
        restore_btn = tk.Button(bottom_frame, text="还原", command=self.restore_image, width=15)
        restore_btn.pack(side=tk.LEFT, padx=20)
        
        # 保存按钮
        save_btn = tk.Button(bottom_frame, text="保存图像", command=self.save_image, width=15)
        save_btn.pack(side=tk.RIGHT, padx=20)
        
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=[("图像文件", "*.png *.jpg *.jpeg *.bmp"), ("所有文件", "*.*")]
        )
        
        if not file_path:
            return
        
        # 读取图像
        try:
            # 使用cv2读取图像
            image = cv2.imread(file_path)
            if image is None:
                messagebox.showerror("错误", "无法读取图像文件！")
                return
            
            # 检查图像类型（8bit）
            if image.dtype != np.uint8:
                messagebox.showerror("错误", "仅支持8bit图像！")
                return
            
            # 转换为RGB（cv2默认为BGR）
            self.original_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.current_image = self.original_image.copy()
            self.edges_image = None
            self.image_path = file_path
            
            # 显示原始图像
            self.display_image(self.original_image, self.left_canvas)
            
            # 清空右侧画布
            self.right_canvas.delete("all")
            
        except Exception as e:
            messagebox.showerror("错误", f"加载图像时出错: {str(e)}")
    
    def detect_edges(self):
        if self.original_image is None:
            messagebox.showwarning("警告", "请先加载图像！")
            return
        
        algorithm = self.algorithm_var.get()
        
        try:
            if algorithm == "sobel":
                self.edges_image = self.apply_sobel()
            else:  # canny
                self.edges_image = self.apply_canny()
            
            # 显示边缘图像
            self.display_image(self.edges_image, self.right_canvas)
            
        except Exception as e:
            messagebox.showerror("错误", f"边缘检测时出错: {str(e)}")
    
    def apply_sobel(self):
        ksize = int(self.sobel_ksize_var.get())
        scale = self.sobel_scale_var.get()
        
        # 检查是否为彩色图像
        if len(self.original_image.shape) == 3:
            # 彩色图像，对每个通道分别处理
            edges = np.zeros_like(self.original_image)
            for channel in range(3):
                sobel_x = cv2.Sobel(self.original_image[:, :, channel], cv2.CV_64F, 1, 0, ksize=ksize)
                sobel_y = cv2.Sobel(self.original_image[:, :, channel], cv2.CV_64F, 0, 1, ksize=ksize)
                sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
                # 应用比例因子并限制在0-255
                sobel_mag = np.clip(sobel_mag * scale, 0, 255).astype(np.uint8)
                edges[:, :, channel] = sobel_mag
        else:
            # 灰度图像
            sobel_x = cv2.Sobel(self.original_image, cv2.CV_64F, 1, 0, ksize=ksize)
            sobel_y = cv2.Sobel(self.original_image, cv2.CV_64F, 0, 1, ksize=ksize)
            sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
            edges = np.clip(sobel_mag * scale, 0, 255).astype(np.uint8)
        
        return edges
    
    def apply_canny(self):
        low_threshold = self.canny_low_var.get()
        high_threshold = self.canny_high_var.get()
        
        # Canny通常在灰度图像上执行
        if len(self.original_image.shape) == 3:
            # 彩色图像，对每个通道分别执行Canny
            edges = np.zeros_like(self.original_image)
            for channel in range(3):
                channel_edges = cv2.Canny(self.original_image[:, :, channel], 
                                          low_threshold, high_threshold)
                edges[:, :, channel] = channel_edges
        else:
            # 灰度图像
            edges = cv2.Canny(self.original_image, low_threshold, high_threshold)
        
        return edges
    
    def enhance_image(self):
        if self.original_image is None:
            messagebox.showwarning("警告", "请先加载图像！")
            return
        
        if self.edges_image is None:
            messagebox.showwarning("警告", "请先检测边缘！")
            return
        
        try:
            # 将边缘叠加到原图上
            # 检查图像类型
            if len(self.original_image.shape) == 3:
                # 彩色图像，三个通道分别叠加
                enhanced = np.zeros_like(self.original_image)
                for channel in range(3):
                    # 叠加边缘，超过255的取255
                    enhanced_channel = self.original_image[:, :, channel].astype(np.int32) + \
                                      self.edges_image[:, :, channel].astype(np.int32)
                    enhanced[:, :, channel] = np.clip(enhanced_channel, 0, 255).astype(np.uint8)
            else:
                # 灰度图像
                enhanced = self.original_image.astype(np.int32) + self.edges_image.astype(np.int32)
                enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
            
            self.current_image = enhanced
            self.display_image(self.current_image, self.left_canvas)
            
        except Exception as e:
            messagebox.showerror("错误", f"图像增强时出错: {str(e)}")
    
    def restore_image(self):
        if self.original_image is None:
            messagebox.showwarning("警告", "没有可还原的图像！")
            return
        
        # 恢复原始图像
        self.current_image = self.original_image.copy()
        self.display_image(self.current_image, self.left_canvas)
    
    def save_image(self):
        if self.current_image is None:
            messagebox.showwarning("警告", "没有可保存的图像！")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存图像",
            defaultextension=".png",
            filetypes=[("PNG图像", "*.png"), ("JPEG图像", "*.jpg"), ("BMP图像", "*.bmp")]
        )
        
        if not file_path:
            return
        
        try:
            # 转换为BGR并保存
            if len(self.current_image.shape) == 3:
                save_image = cv2.cvtColor(self.current_image, cv2.COLOR_RGB2BGR)
            else:
                save_image = self.current_image
            
            cv2.imwrite(file_path, save_image)
            messagebox.showinfo("成功", "图像已保存！")
            
        except Exception as e:
            messagebox.showerror("错误", f"保存图像时出错: {str(e)}")
    
    def display_image(self, image, canvas):
        # 清空画布
        canvas.delete("all")
        
        # 获取画布尺寸
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            # 画布还没初始化，使用默认尺寸
            canvas_width = 500
            canvas_height = 400
        
        # 转换为PIL图像
        if len(image.shape) == 3:
            pil_image = Image.fromarray(image)
        else:
            pil_image = Image.fromarray(image, mode="L")
        
        # 计算缩放比例
        img_width, img_height = pil_image.size
        scale = min(canvas_width / img_width, canvas_height / img_height)
        
        if scale < 1:
            # 需要缩放
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            pil_image = pil_image.resize((new_width, new_height), Image.LANCZOS)
        else:
            new_width = img_width
            new_height = img_height
        
        # 转换为PhotoImage，并为每个画布维护独立的引用
        tk_image = ImageTk.PhotoImage(pil_image)
        # 使用画布的id作为键，存储图像引用，防止被垃圾回收
        self.tk_images[id(canvas)] = tk_image
        
        # 在画布中心显示
        x = canvas_width // 2
        y = canvas_height // 2
        canvas.create_image(x, y, image=tk_image, anchor=tk.CENTER)


def main():
    root = tk.Tk()
    app = EdgeEnhancementTool(root)
    root.mainloop()


if __name__ == "__main__":
    main()
