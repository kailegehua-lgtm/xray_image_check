import cv2
import numpy as np
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

class ComponentAnnotationTool:
    def __init__(self, root):
        self.root = root
        self.root.title("Xray零部件标注工具")
        
        self.current_image = None
        self.current_image_path = None
        self.annotations = []
        self.current_class = 0
        self.drawing = False
        self.start_x = None
        self.start_y = None
        self.scale = 1.0
        
        self.classes = ["主板", "电池", "摄像头", "尾插小板"]
        self.class_colors = {
            "主板": (255, 0, 0),
            "电池": (0, 255, 0),
            "摄像头": (0, 0, 255),
            "尾插小板": (255, 255, 0)
        }
        
        self.setup_ui()
        
    def setup_ui(self):
        top_frame = tk.Frame(self.root)
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        
        tk.Button(top_frame, text="打开图片", command=self.open_image).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="保存标注", command=self.save_annotations).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="撤销上一个", command=self.undo_last).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="清空标注", command=self.clear_annotations).pack(side=tk.LEFT, padx=5)
        
        class_frame = tk.Frame(self.root)
        class_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        
        tk.Label(class_frame, text="当前类别:").pack(side=tk.LEFT)
        self.class_var = tk.StringVar(value=self.classes[0])
        class_menu = tk.OptionMenu(class_frame, self.class_var, *self.classes, command=self.change_class)
        class_menu.pack(side=tk.LEFT, padx=5)
        
        self.canvas = tk.Canvas(self.root, cursor="cross")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        self.canvas.bind("<Button-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        
        self.status_label = tk.Label(self.root, text="请打开图片开始标注", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.info_label = tk.Label(self.root, text="", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.info_label.pack(side=tk.BOTTOM, fill=tk.X)
        
    def change_class(self, value):
        self.current_class = self.classes.index(value)
        
    def open_image(self):
        file_path = filedialog.askopenfilename(
            title="选择Xray图片",
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp *.tiff")]
        )
        if file_path:
            self.load_image(file_path)
            
    def load_image(self, file_path):
        try:
            self.current_image_path = file_path
            
            img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            
            if img is None:
                print(f"错误: 无法加载图片 {file_path}")
                self.update_status(f"错误: 无法加载图片")
                return
            
            self.current_image = img
            
            if len(self.current_image.shape) == 2:
                self.current_image = cv2.cvtColor(self.current_image, cv2.COLOR_GRAY2RGB)
            elif len(self.current_image.shape) == 3 and self.current_image.shape[2] == 3:
                self.current_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            
            self.annotations = []
            
            h, w = self.current_image.shape[:2]
            max_size = 800
            if h > max_size or w > max_size:
                scale = max_size / max(h, w)
                self.scale = scale
                new_h, new_w = int(h * scale), int(w * scale)
                self.display_image = cv2.resize(self.current_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            else:
                self.scale = 1.0
                self.display_image = self.current_image.copy()
                
            if not isinstance(self.display_image, np.ndarray):
                print(f"错误: display_image不是numpy数组: {type(self.display_image)}")
                return
                
            self.show_image()
            self.update_status(f"已加载: {os.path.basename(file_path)}")
            self.update_info(f"图片尺寸: {self.display_image.shape[1]}×{self.display_image.shape[0]}")
            
        except Exception as e:
            print(f"加载图片时出错: {e}")
            import traceback
            traceback.print_exc()
            self.update_status(f"加载图片失败: {str(e)}")
            return
        
    def show_image(self):
        if self.display_image is not None:
            try:
                img = self.display_image.copy()
                
                for ann in self.annotations:
                    x1, y1, x2, y2 = ann['bbox']
                    x1, y1, x2, y2 = int(x1 * self.scale), int(y1 * self.scale), int(x2 * self.scale), int(y2 * self.scale)
                    color = self.class_colors[ann['class']]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, ann['class'], (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                try:
                    img_pil = Image.fromarray(img)
                    img_tk = ImageTk.PhotoImage(img_pil)
                    
                    self.canvas.delete("all")
                    self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
                    self.canvas.image = img_tk
                    self.canvas.config(width=img_pil.width, height=img_pil.height)
                except Exception as e:
                    print(f"图片格式不支持: {e}")
                    self.update_status(f"图片格式不支持: {str(e)}")
                    self.update_info(f"图片形状: {img.shape}, 数据类型: {img.dtype}")
            except Exception as e:
                print(f"显示图片时出错: {e}")
                import traceback
                traceback.print_exc()
                self.update_status(f"显示图片错误: {e}")
            
    def on_mouse_down(self, event):
        self.drawing = True
        self.start_x = event.x
        self.start_y = event.y
        
    def on_mouse_drag(self, event):
        if self.drawing:
            self.show_image()
            color = self.class_colors[self.classes[self.current_class]]
            self.canvas.create_rectangle(
                self.start_x, self.start_y, event.x, event.y,
                outline="#" + "".join(f"{c:02x}" for c in color), width=2
            )
            
    def on_mouse_up(self, event):
        if self.drawing:
            self.drawing = False
            
            x1 = min(self.start_x, event.x) / self.scale
            y1 = min(self.start_y, event.y) / self.scale
            x2 = max(self.start_x, event.x) / self.scale
            y2 = max(self.start_y, event.y) / self.scale
            
            if x2 - x1 > 5 and y2 - y1 > 5:
                self.annotations.append({
                    'class': self.classes[self.current_class],
                    'bbox': [x1, y1, x2, y2]
                })
                self.show_image()
                self.update_info(f"已标注 {len(self.annotations)} 个零部件")
                
    def undo_last(self):
        if self.annotations:
            self.annotations.pop()
            self.show_image()
            self.update_info(f"已标注 {len(self.annotations)} 个零部件")
            
    def clear_annotations(self):
        self.annotations = []
        self.show_image()
        self.update_info("已清空所有标注")
        
    def save_annotations(self):
        if self.current_image_path is None:
            messagebox.showwarning("警告", "请先打开图片")
            return
            
        if not self.annotations:
            messagebox.showwarning("警告", "没有标注内容")
            return
            
        save_path = filedialog.asksaveasfilename(
            title="保存标注文件",
            defaultextension=".json",
            filetypes=[("JSON文件", "*.json")]
        )
        
        if save_path:
            annotation_data = {
                'image_path': self.current_image_path,
                'image_size': self.current_image.shape[:2],
                'annotations': self.annotations
            }
            
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(annotation_data, f, ensure_ascii=False, indent=2)
            
            self.update_status(f"标注已保存: {save_path}")
            messagebox.showinfo("成功", "标注已保存")
            
    def update_status(self, message):
        self.status_label.config(text=message)
        
    def update_info(self, message):
        self.info_label.config(text=message)

def main():
    root = tk.Tk()
    root.geometry("1000x800")
    app = ComponentAnnotationTool(root)
    root.mainloop()

if __name__ == "__main__":
    main()