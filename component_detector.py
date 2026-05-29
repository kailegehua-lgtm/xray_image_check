import torch
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import json
from ultralytics import YOLO
import app_config
from image_processing import ImagePreprocessor

class ComponentDetector:
    def __init__(self, model_path: Optional[str] = None):
        self.classes = app_config.app_config.get('component_detection.classes', ['主板', '电池', '摄像头', '尾插小板'])
        self.confidence_threshold = app_config.app_config.get('component_detection.confidence_threshold', 0.5)
        self.nms_threshold = app_config.app_config.get('component_detection.nms_threshold', 0.5)
        self.device = app_config.app_config.get('inference.device', 'cpu')
        
        self.preprocessor = ImagePreprocessor()
        self.model = None
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            self.model = YOLO('yolov8n.pt')
            self.model.to(self.device)
    
    def load_model(self, model_path: str) -> None:
        self.model = YOLO(model_path)
        self.model.to(self.device)
    
    def train(self, data_yaml: str, epochs: int = 100, batch_size: int = 8) -> None:
        self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            device=self.device,
            verbose=True
        )
    
    def detect(self, image: np.ndarray) -> List[Dict]:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        results = self.model(image, conf=self.confidence_threshold, iou=self.nms_threshold)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                if class_id < len(self.classes):
                    detections.append({
                        'class': self.classes[class_id],
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': confidence
                    })
        
        return detections
    
    def detect_batch(self, images: List[np.ndarray]) -> List[List[Dict]]:
        all_detections = []
        for image in images:
            detections = self.detect(image)
            all_detections.append(detections)
        return all_detections
    
    def save_model(self, save_path: str) -> None:
        if self.model:
            self.model.save(save_path)
    
    def export_model(self, export_path: str, format: str = 'onnx') -> None:
        if self.model:
            self.model.export(format=format)

class AnnotationConverter:
    @staticmethod
    def convert_to_yolo_format(annotation_data: Dict, image_size: Tuple[int, int]) -> List[str]:
        height, width = image_size
        yolo_annotations = []
        
        for ann in annotation_data['annotations']:
            class_name = ann['class']
            bbox = ann['bbox']
            
            x1, y1, x2, y2 = bbox
            x_center = (x1 + x2) / 2 / width
            y_center = (y1 + y2) / 2 / height
            bbox_width = (x2 - x1) / width
            bbox_height = (y2 - y1) / height
            
            class_id = app_config.app_config.get('component_detection.classes', []).index(class_name)
            
            yolo_line = f"{class_id} {x_center} {y_center} {bbox_width} {bbox_height}"
            yolo_annotations.append(yolo_line)
        
        return yolo_annotations
    
    @staticmethod
    def create_yolo_dataset(annotation_dir: str, output_dir: str) -> None:
        annotation_files = list(Path(annotation_dir).glob('*.json'))
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for ann_file in annotation_files:
            with open(ann_file, 'r', encoding='utf-8') as f:
                annotation_data = json.load(f)
            
            image_path = annotation_data['image_path']
            image_size = annotation_data['image_size']
            
            yolo_annotations = AnnotationConverter.convert_to_yolo_format(
                annotation_data, image_size
            )
            
            txt_filename = ann_file.stem + '.txt'
            txt_path = output_path / txt_filename
            
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(yolo_annotations))

def create_data_yaml(train_dir: str, val_dir: str, output_path: str) -> None:
    classes = app_config.app_config.get('component_detection.classes', [])
    
    data_yaml = {
        'path': str(Path(train_dir).parent),
        'train': str(Path(train_dir).name),
        'val': str(Path(val_dir).name),
        'nc': len(classes),
        'names': {i: name for i, name in enumerate(classes)}
    }
    
    import yaml
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(data_yaml, f, allow_unicode=True, default_flow_style=False)