import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

image_path = r"c:\Users\kaihua\Documents\trae_projects\xray_image_check\20260324115439469513_20260326_104219.546_VX8202103B_sub.png"

img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

print("=== 图像基本信息 ===")
print(f"尺寸: {img.shape[1]}×{img.shape[0]} (宽×高)")
print(f"数据类型: {img.dtype}")
print(f"文件名: VX8202103B_sub.png")

print("\n=== 亮度分析 ===")
print(f"最小值: {img.min()}")
print(f"最大值: {img.max()}")
print(f"平均值: {img.mean():.2f}")
print(f"中位数: {np.median(img):.2f}")
print(f"标准差: {img.std():.2f}")

print("\n=== 图像质量评估 ===")
dark_pixels = np.sum(img < 50)
bright_pixels = np.sum(img > 200)
total_pixels = img.size
print(f"暗像素(<50): {dark_pixels/total_pixels*100:.2f}%")
print(f"亮像素(>200): {bright_pixels/total_pixels*100:.2f}%")

print("\n=== 方向识别分析 ===")
print("分析图像特征以识别拍摄方向...")

h, w = img.shape
top_region = img[:h//4, :]
bottom_region = img[3*h//4:, :]
left_region = img[:, :w//4]
right_region = img[:, 3*w//4:]

print(f"上区域平均亮度: {top_region.mean():.2f}")
print(f"下区域平均亮度: {bottom_region.mean():.2f}")
print(f"左区域平均亮度: {left_region.mean():.2f}")
print(f"右区域平均亮度: {right_region.mean():.2f}")

print("\n=== 边缘检测分析 ===")
edges = cv2.Canny(img, 50, 150)
edge_density = np.sum(edges > 0) / edges.size * 100
print(f"边缘密度: {edge_density:.2f}%")

print("\n=== 关键特征区域分析 ===")
center_h, center_w = h // 2, w // 2
center_region = img[center_h-h//4:center_h+h//4, center_w-w//4:center_w+w//4]
print(f"中心区域平均亮度: {center_region.mean():.2f}")
print(f"中心区域亮度标准差: {center_region.std():.2f}")

print("\n=== 预处理建议 ===")
print("1. 亮度增强: CLAHE (对比度受限的自适应直方图均衡化)")
print("2. 方向识别: 基于摄像头/电池位置的亮度特征")
print("3. 图像归一化: Resize到统一尺寸")
print("4. 噪声处理: 轻微高斯滤波")

print("\n=== 模型选择建议 ===")
print("推荐方案: PaDiM (Patch Distribution Modeling)")
print("理由:")
print("- 适合工业缺陷检测")
print("- 只需要无缺陷样本")
print("- 推理速度快")
print("- 可以处理不同机型的特征差异")
print("- 支持异常定位（虽然本期不需要）")