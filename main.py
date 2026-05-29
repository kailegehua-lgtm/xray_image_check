import sys
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description='Xray图片识别工具')
    parser.add_argument('--mode', type=str, default='web', 
                       choices=['web', 'annotate', 'train', 'detect'],
                       help='运行模式: web(启动Web服务), annotate(标注工具), train(训练模型), detect(单张图片检测)')
    parser.add_argument('--image', type=str, help='图片路径（用于detect模式）')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    
    args = parser.parse_args()
    
    if args.mode == 'web':
        print("启动Web服务...")
        print("访问地址: http://localhost:5000")
        from web_app import app
        import app_config
        app.run(
            host=app_config.app_config.get('web.host', '0.0.0.0'),
            port=app_config.app_config.get('web.port', 5000),
            debug=app_config.app_config.get('web.debug', False)
        )
    
    elif args.mode == 'annotate':
        print("启动标注工具...")
        from annotation_tool import main as annotate_main
        annotate_main()
    
    elif args.mode == 'train':
        print("训练模型...")
        print("请参考README.md中的训练说明")
        print("或使用以下Python脚本进行训练:")
        print("  python train_component_detector.py")
        print("  python train_anomaly_detector.py")
    
    elif args.mode == 'detect':
        if not args.image:
            print("错误: 请指定图片路径 --image <path>")
            sys.exit(1)
        
        print(f"检测图片: {args.image}")
        
        from detection_engine import DetectionEngine
        from image_processing import load_image
        
        engine = DetectionEngine()
        result = engine.detect_single(args.image)
        
        print("\n检测结果:")
        print(f"  成功: {result['success']}")
        
        if result['success']:
            print(f"  零部件: {[c['class'] for c in result['components']]}")
            print(f"  旋转: {result['rotation']}度")
            print(f"  方向置信度: {result['orientation_confidence']:.2f}")
            print(f"  异常检测:")
            
            for anomaly_type, score in result['anomaly_scores'].items():
                status = "✓" if score >= 0.5 else "✗"
                print(f"    {status} {anomaly_type}: {score:.2f}")
            
            print(f"\n  检测到的异常:")
            if result['detected_anomalies']:
                for anomaly_type, score in result['detected_anomalies'].items():
                    print(f"    • {anomaly_type}: {score:.2f}")
            else:
                print("    无异常")
        else:
            print(f"  错误: {result['error']}")

if __name__ == '__main__':
    main()