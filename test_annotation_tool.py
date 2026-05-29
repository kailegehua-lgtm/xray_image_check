import sys
import os
from pathlib import Path

def test_annotation_tool():
    print("测试标注工具...")
    
    try:
        import cv2
        print("  ✓ OpenCV导入成功")
    except ImportError as e:
        print(f"  ✗ OpenCV导入失败: {e}")
        return False
    
    try:
        import numpy as np
        print("  ✓ NumPy导入成功")
    except ImportError as e:
        print(f"  ✗ NumPy导入失败: {e}")
        return False
    
    try:
        from PIL import Image, ImageTk
        print("  ✓ Pillow导入成功")
    except ImportError as e:
        print(f"  ✗ Pillow导入失败: {e}")
        return False
    
    try:
        import tkinter as tk
        print("  ✓ Tkinter导入成功")
        
        root = tk.Tk()
        root.withdraw()
        print("  ✓ Tkinter测试成功")
        root.destroy()
    except Exception as e:
        print(f"  ✗ Tkinter测试失败: {e}")
        return False
    
    try:
        import json
        print("  ✓ JSON模块导入成功")
    except ImportError as e:
        print(f"  ✗ JSON模块导入失败: {e}")
        return False
    
    print("\n检查标注工具文件...")
    annotation_file = Path("annotation_tool.py")
    if annotation_file.exists():
        print(f"  ✓ 标注工具文件存在: {annotation_file}")
    else:
        print(f"  ✗ 标注工具文件不存在: {annotation_file}")
        return False
    
    print("\n检查样本图片...")
    sample_images = list(Path(".").glob("*.png")) + list(Path(".").glob("*.jpg"))
    if sample_images:
        print(f"  ✓ 找到 {len(sample_images)} 个样本图片")
        for img in sample_images[:3]:
            print(f"    - {img.name}")
    else:
        print("  ⚠ 未找到样本图片")
    
    print("\n✓ 标注工具测试通过！")
    print("\n使用方法:")
    print("1. 直接运行: python annotation_tool.py")
    print("2. 或者在PowerShell中运行: .\\annotation_tool.py")
    print("3. 标注工具会打开一个图形界面窗口")
    print("4. 使用界面中的按钮进行标注操作")
    
    return True

if __name__ == '__main__':
    success = test_annotation_tool()
    sys.exit(0 if success else 1)