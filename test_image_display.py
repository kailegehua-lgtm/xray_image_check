import cv2
import numpy as np
from PIL import Image
from pathlib import Path

def test_image_loading():
    print("测试图片加载和显示功能...")
    
    sample_image = Path("20260324115439469513_20260326_104219.546_VX8202103B_sub.png")
    
    if not sample_image.exists():
        print(f"  ✗ 样本图片不存在: {sample_image}")
        return False
    
    print(f"  ✓ 找到样本图片: {sample_image.name}")
    
    try:
        img = cv2.imread(str(sample_image))
        if img is None:
            print("  ✗ OpenCV无法加载图片")
            return False
        
        print(f"  ✓ OpenCV加载成功: {img.shape}")
        
        if len(img.shape) == 2:
            print("  ✓ 图片是灰度图 (2D)")
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            print(f"  ✓ 转换为RGB: {img_rgb.shape}")
        elif len(img.shape) == 3:
            print("  ✓ 图片是彩色图 (3D)")
            if img.shape[2] == 3:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                print(f"  ✓ 转换BGR到RGB: {img_rgb.shape}")
            else:
                img_rgb = img
                print(f"  ✓ 图片已经是RGB格式: {img_rgb.shape}")
        
        h, w = img_rgb.shape[:2]
        print(f"  ✓ 图片尺寸: {w}×{h}")
        
        max_size = 800
        if h > max_size or w > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            img_resized = cv2.resize(img_rgb, (new_w, new_h))
            print(f"  ✓ 图片缩放: {new_w}×{new_h} (缩放因子: {scale:.2f})")
        else:
            img_resized = img_rgb.copy()
            print(f"  ✓ 图片无需缩放")
        
        try:
            img_pil = Image.fromarray(img_resized)
            print(f"  ✓ 转换为PIL Image: {img_pil.size}")
            print(f"  ✓ 图片模式: {img_pil.mode}")
            return True
        except Exception as e:
            print(f"  ✗ PIL转换失败: {e}")
            return False
            
    except Exception as e:
        print(f"  ✗ 图片处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_image_loading()
    if success:
        print("\n✓ 图片加载和显示功能测试通过！")
        print("\n标注工具应该能够正常显示图片了。")
    else:
        print("\n✗ 图片加载和显示功能测试失败！")