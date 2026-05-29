import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
import json
import os
from pathlib import Path

class SimpleAnnotationTool:
    def __init__(self, root):
        self.root = root
        self.root.title("Xray零部件标注工具")
        self.root.geometry("1000x800")
        
        self.current_image = None
        self.current_image_path = None
        self.annotations = []
        self.current_class = 0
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
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)
        
        tk.Button(top_frame, text="打开图片", command=self.open_image, width=15).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="保存标注", command=self.save_annotations, width=15).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="撤销上一个", command=self.undo_last, width=15).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="清空标注", command=self.clear_annotations, width=15).pack(side=tk.LEFT, padx=5)
        
        class_frame = tk.Frame(top_frame)
        class_frame.pack(side=tk.LEFT, padx=20)
        
        tk.Label(class_frame, text="类别:").pack(side=tk.LEFT)
        self.class_var = tk.StringVar(value=self.classes[0])
        class_menu = tk.OptionMenu(class_frame, self.class_var, *self.classes, command=self.change_class)
        class_menu.pack(side=tk.LEFT)
        
        self.canvas = tk.Canvas(self.root, bg='white')
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.status_label = tk.Label(self.root, text="请打开图片开始标注", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.info_label = tk.Label(self.root, text="", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.info_label.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.canvas.bind("<Button-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        
    def change_class(self, class_name):
        self.current_class = self.classes.index(class_name)
        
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
            
            img = cv2.imread(file_path)
            if img is None:
                messagebox.showerror("错误", "无法加载图片")
                self.status_label.config(text="错误: 无法加载图片")
                return
            
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif len(img.shape) == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            self.current_image = img
            self.annotations = []
            
            h, w = img.shape[:2]
            max_size = 800
            if h > max_size or w > max_size:
                scale = max_size / max(h, w)
                self.scale = scale
                new_h, new_w = int(h * scale), int(w * scale)
                self.display_image = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            else:
                self.scale = 1.0
                self.display_image = img.copy()
                
            self.show_image()
            self.status_label.config(text=f"已加载: {os.path.basename(file_path)}")
            self.info_label.config(text=f"图片尺寸: {self.current_image.shape[1]}×{self.current_image.shape[0]}")
            
        except Exception as e:
            messagebox.showerror("错误", f"加载图片失败: {e}")
            self.status_label.config(text="错误: 加载图片失败")
        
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
                
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                elif len(img.shape) == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
                
                img_pil = Image.fromarray(img)
                img_tk = ImageTk.PhotoImage(img_pil)
                
                self.canvas.delete("all")
                self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
                self.canvas.image = img_tk
                self.canvas.config(width=img_pil.width, height=img_pil.height)
            except Exception as e:
                messagebox.showerror("错误", f"显示图片失败: {e}")
        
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
            
            x1, y1 = x2, y2 = self.start_x, self.start_y, event.x, event.y
            x1, y1, x2, y2 = min(x1, x2) / self.scale, min(y1, y2) / self.scale, max(x2, event.x) / self.scale, max(y2, event.y) / self.scale
            
            if x2 - x1 > 5 and y2 - y1 > 5:
                self.annotations.append({
                    'class': self.classes[self.current_class],
                    'bbox': [x1, y1, x2, y2]
                })
                self.show_image()
                self.info_label.config(text=f"已标注 {len(self.annotations)} 个零部件")
        
    def undo_last(self):
        if self.annotations:
            self.annotations.pop()
            self.show_image()
            self.info_label.config(text=f"已标注 {len(self.annotations)} 个零部件")
        
    def clear_annotations(self):
        self.annotations = []
        self.show_image()
        self.info_label.config(text="已清空所有标注")
        
    def save_annotations(self):
        if not self.current_image_path:
            messagebox.showwarning("警告", "请先打开图片")
            return
        
        if not self.annotations:
            messagebox.showwarning("警告", "没有标注内容")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存标注",
            defaultextension=".json",
            filetypes=[("JSON文件", "*.json")]
        )
        
        if file_path:
            try:
                annotation_data = {
                    'image_path': self.current_image_path,
                    'image_size': list(self.current_image.shape[:2]),
                    'annotations': self.annotations
                }
                
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(annotation_data, f, ensure_ascii=False, indent=2)
                
                messagebox.showinfo("成功", f"标注已保存到: {os.path.basename(file_path)}")
                self.status_label.config(text=f"标注已保存: {os.path.basename(file_path)}")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {e}")

def main():
    root = tk.Tk()
    app = SimpleAnnotationTool(root)
    root.mainloop()

if __name__ == "__main__":
    main()