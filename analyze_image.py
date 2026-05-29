import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

image_path = r"c:\Users\kaihua\Documents\trae_projects\xray_image_check\20260324115439469513_20260326_104219.546_VX8202103B_sub.png"

img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    print("无法读取图片")
else:
    print(f"图片尺寸: {img.shape}")
    print(f"数据类型: {img.dtype}")
    print(f"最小值: {img.min()}, 最大值: {img.max()}")
    print(f"平均值: {img.mean():.2f}, 标准差: {img.std():.2f}")
    print(f"中位数: {np.median(img):.2f}")
    
    brightness_stats = {
        "min": int(img.min()),
        "max": int(img.max()),
        "mean": float(img.mean()),
        "std": float(img.std()),
        "median": float(np.median(img))
    }
    
    print(f"\n亮度统计:")
    for key, value in brightness_stats.items():
        print(f"  {key}: {value}")