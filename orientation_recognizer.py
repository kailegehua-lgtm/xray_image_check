import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from image_processing import ImageRotator

class OrientationRecognizer:
    def __init__(self):
        self.rotation_needed = 0
        self.orientation_confidence = 0.0
        
    def recognize_orientation(self, detections: List[Dict], image_height: int) -> Tuple[int, float]:
        camera_detections = [d for d in detections if d['class'] == '摄像头']
        battery_detections = [d for d in detections if d['class'] == '电池']
        tailplug_detections = [d for d in detections if d['class'] == '尾插小板']
        
        if not camera_detections or not battery_detections:
            return 0, 0.0
        
        camera_center = self._get_component_center(camera_detections[0])
        battery_center = self._get_component_center(battery_detections[0])
        
        camera_y = camera_center[1]
        battery_y = battery_center[1]
        
        if camera_y < battery_y:
            rotation_needed = 0
            confidence = 0.9
        else:
            rotation_needed = 180
            confidence = 0.9
        
        if tailplug_detections:
            tailplug_center = self._get_component_center(tailplug_detections[0])
            tailplug_y = tailplug_center[1]
            
            if rotation_needed == 0:
                if tailplug_y > battery_y:
                    confidence = min(confidence + 0.1, 1.0)
            else:
                if tailplug_y < battery_y:
                    confidence = min(confidence + 0.1, 1.0)
        
        self.rotation_needed = rotation_needed
        self.orientation_confidence = confidence
        
        return rotation_needed, confidence
    
    def _get_component_center(self, detection: Dict) -> Tuple[float, float]:
        bbox = detection['bbox']
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return (center_x, center_y)
    
    def rotate_image(self, image: np.ndarray, angle: int) -> np.ndarray:
        return ImageRotator.rotate(image, angle)

class AutoRotator:
    def __init__(self):
        self.orientation_recognizer = OrientationRecognizer()
        
    def process_image(self, image: np.ndarray, detections: List[Dict]) -> Tuple[np.ndarray, int, float]:
        rotation_needed, confidence = self.orientation_recognizer.recognize_orientation(
            detections, image.shape[0]
        )
        
        if rotation_needed != 0:
            rotated_image = self.orientation_recognizer.rotate_image(image, rotation_needed)
            return rotated_image, rotation_needed, confidence
        else:
            return image, 0, confidence
    
    def process_batch(self, images: List[np.ndarray], detections_list: List[List[Dict]]) -> List[Tuple[np.ndarray, int, float]]:
        results = []
        for image, detections in zip(images, detections_list):
            rotated_image, rotation, confidence = self.process_image(image, detections)
            results.append((rotated_image, rotation, confidence))
        return results

def test_orientation_recognition():
    import json
    from pathlib import Path
    
    annotation_dir = Path("data/annotations")
    if not annotation_dir.exists():
        print("标注目录不存在，请先进行标注")
        return
    
    annotation_files = list(annotation_dir.glob("*.json"))
    if not annotation_files:
        print("没有找到标注文件")
        return
    
    recognizer = OrientationRecognizer()
    
    for ann_file in annotation_files[:5]:
        with open(ann_file, 'r', encoding='utf-8') as f:
            annotation_data = json.load(f)
        
        image_path = annotation_data['image_path']
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            print(f"无法加载图片: {image_path}")
            continue
        
        detections = annotation_data['annotations']
        rotation, confidence = recognizer.recognize_orientation(detections, image.shape[0])
        
        print(f"图片: {ann_file.name}")
        print(f"  需要旋转: {rotation}度")
        print(f"  置信度: {confidence:.2f}")
        print()

if __name__ == "__main__":
    test_orientation_recognition()