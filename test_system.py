import sys
from pathlib import Path

def test_imports():
    print("测试导入模块...")
    try:
        import cv2
        print("  ✓ OpenCV")
    except ImportError as e:
        print(f"  ✗ OpenCV: {e}")
        return False
    
    try:
        import numpy as np
        print("  ✓ NumPy")
    except ImportError as e:
        print(f"  ✗ NumPy: {e}")
        return False
    
    try:
        import torch
        print(f"  ✓ PyTorch (CUDA可用: {torch.cuda.is_available()})")
    except ImportError as e:
        print(f"  ✗ PyTorch: {e}")
        return False
    
    try:
        import yaml
        print("  ✓ PyYAML")
    except ImportError as e:
        print(f"  ✗ PyYAML: {e}")
        return False
    
    try:
        from flask import Flask
        print("  ✓ Flask")
    except ImportError as e:
        print(f"  ✗ Flask: {e}")
        return False
    
    try:
        from ultralytics import YOLO
        print("  ✓ Ultralytics")
    except ImportError as e:
        print(f"  ✗ Ultralytics: {e}")
        return False
    
    return True

def test_config():
    print("\n测试配置...")
    try:
        import app_config
        print("  ✓ 配置模块加载成功")
        print(f"  ✓ 图像尺寸: {app_config.app_config.get('image.target_height')}×{app_config.app_config.get('image.target_width')}")
        print(f"  ✓ 异常类型: {app_config.app_config.get('anomaly_detection.anomaly_types')}")
        return True
    except Exception as e:
        print(f"  ✗ 配置加载失败: {e}")
        return False

def test_image_processing():
    print("\n测试图像处理...")
    try:
        from image_processing import ImagePreprocessor, load_image, save_image
        
        preprocessor = ImagePreprocessor()
        print("  ✓ 图像预处理器创建成功")
        
        sample_image = Path("20260324115439469513_20260326_104219.546_VX8202103B_sub.png")
        if sample_image.exists():
            img = load_image(str(sample_image))
            print(f"  ✓ 图片加载成功: {img.shape}")
            
            processed = preprocessor.preprocess(img, resize=False, normalize=False)
            print(f"  ✓ 图片预处理成功: {processed.shape}")
        else:
            print("  ⚠ 样本图片不存在，跳过图像处理测试")
        
        return True
    except Exception as e:
        print(f"  ✗ 图像处理测试失败: {e}")
        return False

def test_component_detector():
    print("\n测试零部件检测器...")
    try:
        from component_detector import ComponentDetector
        
        detector = ComponentDetector()
        print("  ✓ 零部件检测器创建成功")
        print("  ⚠ 需要训练后才能使用检测功能")
        return True
    except Exception as e:
        print(f"  ✗ 零部件检测器测试失败: {e}")
        return False

def test_anomaly_detector():
    print("\n测试异常检测器...")
    try:
        from anomaly_detector import AnomalyDetector
        
        detector = AnomalyDetector()
        print("  ✓ 异常检测器创建成功")
        print("  ⚠ 需要训练后才能使用检测功能")
        return True
    except Exception as e:
        print(f"  ✗ 异常检测器测试失败: {e}")
        return False

def test_detection_engine():
    print("\n测试检测引擎...")
    try:
        from detection_engine import DetectionEngine, TaskManager
        
        engine = DetectionEngine()
        print("  ✓ 检测引擎创建成功")
        
        task_manager = TaskManager()
        print("  ✓ 任务管理器创建成功")
        return True
    except Exception as e:
        print(f"  ✗ 检测引擎测试失败: {e}")
        return False

def test_web_app():
    print("\n测试Web应用...")
    try:
        from web_app import app, task_manager
        print("  ✓ Web应用创建成功")
        print("  ⚠ 需要启动服务后才能访问Web界面")
        return True
    except Exception as e:
        print(f"  ✗ Web应用测试失败: {e}")
        return False

def test_directories():
    print("\n测试目录结构...")
    try:
        import app_config
        from pathlib import Path
        
        dirs_to_check = [
            app_config.app_config.get('data.train_dir'),
            app_config.app_config.get('data.test_dir'),
            app_config.app_config.get('data.annotation_dir'),
            app_config.app_config.get('data.model_dir'),
            app_config.app_config.get('data.cache_dir'),
            app_config.app_config.get('data.history_dir')
        ]
        
        for dir_path in dirs_to_check:
            path = Path(dir_path)
            if path.exists():
                print(f"  ✓ {dir_path}")
            else:
                print(f"  ⚠ {dir_path} (不存在)")
        
        return True
    except Exception as e:
        print(f"  ✗ 目录结构测试失败: {e}")
        return False

def main():
    print("=" * 60)
    print("Xray图片识别工具 - 系统测试")
    print("=" * 60)
    
    all_passed = True
    
    all_passed &= test_imports()
    all_passed &= test_config()
    all_passed &= test_image_processing()
    all_passed &= test_component_detector()
    all_passed &= test_anomaly_detector()
    all_passed &= test_detection_engine()
    all_passed &= test_web_app()
    all_passed &= test_directories()
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ 所有测试通过！系统可以正常运行。")
        print("\n下一步:")
        print("1. 使用标注工具标注零部件: python annotation_tool.py")
        print("2. 训练模型（参考README.md）")
        print("3. 启动Web服务: python main.py --mode web")
    else:
        print("✗ 部分测试失败，请检查错误信息。")
        print("\n常见问题:")
        print("1. 缺少依赖包: pip install -r requirements.txt")
        print("2. 配置文件错误: 检查config.yaml")
        print("3. 目录权限问题: 确保有读写权限")
    print("=" * 60)

if __name__ == '__main__':
    main()