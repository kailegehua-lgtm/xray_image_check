# Xray图片识别工具使用说明

## 项目概述

这是一个用于二手安卓手机Xray图片识别和判断的工具，包括型号识别和异常检测功能。

## 功能特性

- ✅ 零标注异常检测（基于无缺陷样本）
- ✅ 自动识别手机型号
- ✅ 自动检测5种异常类型：屏蔽罩缺失、电池异常、外壳异常、主板异常、螺丝缺失
- ✅ 基于零部件检测的方向识别和自动旋转
- ✅ 支持多机型，支持新机型快速接入
- ✅ Web界面，支持批量处理
- ✅ 实时进度显示
- ✅ 报告导出（CSV格式）
- ✅ 历史记录功能

## 安装依赖

```bash
pip install -r requirements.txt
```

## 项目结构

```
xray_image_check/
├── annotation_tool.py          # 零部件标注工具
├── config.py                   # 配置管理
├── config.yaml                 # 配置文件
├── image_processing.py         # 图像预处理模块
├── component_detector.py        # 零部件检测模块
├── orientation_recognizer.py   # 方向识别模块
├── anomaly_detector.py         # 异常检测模块
├── detection_engine.py         # 检测引擎
├── web_app.py                  # Web应用
├── requirements.txt            # 依赖包
├── data/                       # 数据目录
│   ├── train/                  # 训练数据
│   ├── test/                   # 测试数据
│   ├── annotations/            # 标注数据
│   ├── models/                 # 模型文件
│   ├── cache/                  # 缓存目录
│   └── history/                # 历史记录
└── README.md                   # 使用说明
```

## 使用流程

### 1. 数据准备

#### 1.1 标注零部件

使用标注工具标注关键零部件位置：

```bash
python annotation_tool.py
```

标注步骤：
1. 点击"打开图片"选择Xray图片
2. 选择要标注的零部件类别（主板、电池、摄像头、尾插小板）
3. 在图片上拖拽鼠标绘制边界框
4. 点击"保存标注"保存标注结果

#### 1.2 准备训练数据

将标注好的图片和标注文件整理到对应目录：

```
data/
├── train/
│   ├── images/
│   │   ├── image1.png
│   │   └── image2.png
│   └── labels/
│       ├── image1.txt
│       └── image2.txt
└── annotations/
    ├── annotation1.json
    └── annotation2.json
```

### 2. 模型训练

#### 2.1 训练零部件检测模型

```python
from component_detector import ComponentDetector, AnnotationConverter, create_data_yaml

# 转换标注格式
AnnotationConverter.create_yolo_dataset('data/annotations', 'data/train/labels')

# 创建数据配置文件
create_data_yaml('data/train', 'data/test', 'data.yaml')

# 训练模型
detector = ComponentDetector()
detector.train('data.yaml', epochs=100, batch_size=8)

# 保存模型
detector.save_model('models/component_detector.pt')
```

#### 2.2 训练异常检测模型

```python
from anomaly_detector import AnomalyDetector
from image_processing import load_image
from pathlib import Path
import cv2

# 加载无缺陷样本
normal_images = []
image_dir = Path('data/train/normal')
for img_path in image_dir.glob('*.png'):
    img = load_image(str(img_path))
    normal_images.append(img)

# 训练异常检测模型
detector = AnomalyDetector()
detector.train(normal_images)

# 保存模型
detector.save_model('models/anomaly_detector.pt')
```

### 3. 启动Web服务

```bash
python web_app.py
```

服务启动后，在浏览器中访问：`http://localhost:5000`

### 4. 使用Web界面

#### 4.1 图片检测

1. 在"图片检测"标签页中，输入图片URL（每行一个）
2. 点击"开始检测"按钮
3. 等待检测完成，查看检测结果
4. 点击"导出报告"下载CSV格式的检测报告

#### 4.2 历史记录

1. 切换到"历史记录"标签页
2. 查看所有历史检测任务
3. 点击"查看"按钮查看具体检测结果
4. 点击"导出历史记录"下载所有历史记录

## 配置说明

编辑 `config.yaml` 文件可以调整以下配置：

### 图像配置
```yaml
image:
  original_height: 4525      # 原始图像高度
  original_width: 2108       # 原始图像宽度
  target_height: 1024         # 目标图像高度
  target_width: 512           # 目标图像宽度
  channels: 1                 # 图像通道数（1=灰度）
```

### 零部件检测配置
```yaml
component_detection:
  model_type: "yolov8n"       # 模型类型
  classes: ["主板", "电池", "摄像头", "尾插小板"]
  confidence_threshold: 0.5    # 置信度阈值
  nms_threshold: 0.5          # NMS阈值
```

### 异常检测配置
```yaml
anomaly_detection:
  model_type: "padim"         # 模型类型
  backbone: "resnet18"        # 特征提取器
  patch_size: 64              # 补丁大小
  stride: 32                  # 步长
  anomaly_types:              # 异常类型
    - "屏蔽罩缺失"
    - "电池异常"
    - "外壳异常"
    - "主板异常"
    - "螺丝缺失"
  confidence_threshold: 0.5    # 置信度阈值
```

### Web界面配置
```yaml
web:
  host: "0.0.0.0"            # 监听地址
  port: 5000                  # 监听端口
  debug: false                # 调试模式
  max_concurrent_tasks: 4     # 最大并发任务数
```

## 新机型接入

### 快速接入流程

1. 收集20-50个新机型的无缺陷样本
2. 使用标注工具标注零部件位置
3. 训练零部件检测模型（使用少量样本）
4. 训练异常检测模型（使用无缺陷样本）
5. 保存模型并部署

### 代码示例

```python
from component_detector import ComponentDetector
from anomaly_detector import AnomalyDetector
from image_processing import load_image
from pathlib import Path

# 1. 训练零部件检测器
detector = ComponentDetector()
detector.train('data_new_model.yaml', epochs=50, batch_size=4)
detector.save_model('models/new_model_detector.pt')

# 2. 训练异常检测器
normal_images = []
for img_path in Path('data/new_model/normal').glob('*.png'):
    img = load_image(str(img_path))
    normal_images.append(img)

anomaly_detector = AnomalyDetector()
anomaly_detector.train(normal_images)
anomaly_detector.save_model('models/new_model_anomaly.pt')

# 3. 使用新模型
detector = ComponentDetector('models/new_model_detector.pt')
anomaly_detector = AnomalyDetector()
anomaly_detector.load_model('models/new_model_anomaly.pt')
```

## API接口

### 开始检测

```http
POST /api/detect
Content-Type: application/json

{
  "urls": [
    "https://example.com/image1.png",
    "https://example.com/image2.png"
  ]
}
```

响应：
```json
{
  "success": true,
  "task_id": "task_0"
}
```

### 查询任务状态

```http
GET /api/task/{task_id}/status
```

响应：
```json
{
  "task_id": "task_0",
  "status": "running",
  "progress": 5,
  "total": 10,
  "error": null
}
```

### 获取检测结果

```http
GET /api/task/{task_id}/results
```

响应：
```json
{
  "success": true,
  "results": [
    {
      "url": "https://example.com/image1.png",
      "download_success": true,
      "detection_success": true,
      "components": [
        {
          "class": "主板",
          "bbox": [100, 200, 300, 400],
          "confidence": 0.95
        }
      ],
      "rotation": 0,
      "orientation_confidence": 0.9,
      "anomaly_scores": {
        "屏蔽罩缺失": 0.95,
        "电池异常": 0.12,
        "外壳异常": 0.08,
        "主板异常": 0.23,
        "螺丝缺失": 0.05
      },
      "detected_anomalies": {
        "屏蔽罩缺失": 0.95
      }
    }
  ]
}
```

## 性能优化

### 硬件配置建议

- CPU: AMD Ryzen 7 8845H 或更高
- RAM: 32GB 或更高
- GPU: NVIDIA GPU（可选，用于加速训练）

### 推理速度优化

1. 调整并发任务数：修改 `config.yaml` 中的 `max_concurrent_tasks`
2. 使用更小的模型：将 `model_type` 改为 `yolov8n`
3. 调整图像尺寸：减小 `target_height` 和 `target_width`

## 常见问题

### Q1: 标注工具无法启动

A: 确保已安装 tkinter 库，Windows系统通常自带，Linux系统需要安装：
```bash
sudo apt-get install python3-tk
```

### Q2: 模型训练速度慢

A: 
1. 减少训练数据量
2. 减小 batch_size
3. 使用更小的模型（如 yolov8n）
4. 如果有GPU，确保正确安装CUDA

### Q3: 检测准确率不高

A:
1. 增加训练数据量
2. 提高标注质量
3. 调整置信度阈值
4. 针对特定机型训练专用模型

### Q4: Web界面无法访问

A:
1. 检查防火墙设置
2. 确认端口5000未被占用
3. 检查 `config.yaml` 中的host和port配置

## 技术支持

如有问题，请检查：
1. Python版本 >= 3.8
2. 所有依赖包已正确安装
3. 配置文件格式正确
4. 数据目录结构正确

## 更新日志

### v1.0.0 (2026-03-26)
- 初始版本发布
- 实现零部件检测功能
- 实现异常检测功能
- 实现Web界面
- 支持批量处理和历史记录