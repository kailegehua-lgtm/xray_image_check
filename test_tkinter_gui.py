import tkinter as tk
from PIL import Image, ImageTk
import cv2
import numpy as np
from pathlib import Path

def test_tkinter_display():
    print("测试Tkinter图片显示...")
    
    sample_image = Path("20260324115439469513_20260326_104219.546_VX8202103B_sub.png")
    
    if not sample_image.exists():
        print(f"  ✗ 样本图片不存在")
        return False
    
    try:
        img = cv2.imread(str(sample_image))
        if img is None:
            print("  ✗ 无法加载图片")
            return False
        
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        h, w = img.shape[:2]
        max_size = 600
        if h > max_size or w > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))
        
        img_pil = Image.fromarray(img)
        print(f"  ✓ PIL Image创建成功: {img_pil.size}")
        
        root = tk.Tk()
        root.title("测试图片显示")
        root.geometry(f"{img_pil.width + 50}x{img_pil.height + 100}")
        
        canvas = tk.Canvas(root, width=img_pil.width, height=img_pil.height, bg='white')
        canvas.pack(pady=20, padx=20)
        
        img_tk = ImageTk.PhotoImage(img_pil)
        print(f"  ✓ ImageTk创建成功")
        
        canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
        canvas.image = img_tk
        
        label = tk.Label(root, text=f"图片尺寸: {img_pil.width}×{img_pil.height}")
        label.pack()
        
        print("  ✓ GUI窗口创建成功")
        print("\n✓ Tkinter图片显示测试通过！")
        print("如果能看到图片窗口，说明GUI功能正常。")
        
        root.mainloop()
        return True
        
    except Exception as e:
        print(f"  ✗ Tkinter测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    test_tkinter_display()