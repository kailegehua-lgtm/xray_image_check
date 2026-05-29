import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from torchvision import models, transforms
from PIL import Image
import app_config
from image_processing import ImagePreprocessor

class PaDiM:
    def __init__(self, backbone: str = 'resnet18', patch_size: int = 64, stride: int = 32):
        self.backbone_name = backbone
        self.patch_size = patch_size
        self.stride = stride
        self.device = app_config.app_config.get('inference.device', 'cpu')
        
        self.preprocessor = ImagePreprocessor()
        self.feature_extractor = self._create_feature_extractor(backbone)
        self.feature_extractor.to(self.device)
        self.feature_extractor.eval()
        
        self.mean_embeddings = None
        self.covariance_embeddings = None
        self.is_trained = False
        
    def _create_feature_extractor(self, backbone: str) -> nn.Module:
        if backbone == 'resnet18':
            model = models.resnet18(pretrained=True)
            model = nn.Sequential(*list(model.children())[:-2])
        elif backbone == 'resnet50':
            model = models.resnet50(pretrained=True)
            model = nn.Sequential(*list(model.children())[:-2])
        else:
            raise ValueError(f"不支持的backbone: {backbone}")
        
        return model
    
    def extract_features(self, image: np.ndarray) -> torch.Tensor:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        image = Image.fromarray(image)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.feature_extractor(image_tensor)
        
        return features
    
    def extract_patch_features(self, features: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = features.shape
        
        patches = []
        for i in range(0, height - self.patch_size + 1, self.stride):
            for j in range(0, width - self.patch_size + 1, self.stride):
                patch = features[:, :, i:i+self.patch_size, j:j+self.patch_size]
                patch = patch.mean(dim=(2, 3))
                patches.append(patch)
        
        patches = torch.cat(patches, dim=0)
        return patches
    
    def train(self, images: List[np.ndarray]) -> None:
        all_patch_features = []
        
        for image in images:
            image = self.preprocessor.preprocess(image, enhance=True, resize=False, normalize=False)
            features = self.extract_features(image)
            patch_features = self.extract_patch_features(features)
            all_patch_features.append(patch_features)
        
        all_patch_features = torch.cat(all_patch_features, dim=0)
        
        num_patches = all_patch_features.shape[0]
        feature_dim = all_patch_features.shape[1]
        
        self.mean_embeddings = torch.mean(all_patch_features, dim=0)
        
        centered_features = all_patch_features - self.mean_embeddings.unsqueeze(0)
        covariance = torch.matmul(centered_features.T, centered_features) / (num_patches - 1)
        
        epsilon = 1e-6
        self.covariance_embeddings = covariance + epsilon * torch.eye(feature_dim).to(self.device)
        
        self.is_trained = True
    
    def compute_anomaly_score(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        image = self.preprocessor.preprocess(image, enhance=True, resize=False, normalize=False)
        features = self.extract_features(image)
        patch_features = self.extract_patch_features(features)
        
        centered_features = patch_features - self.mean_embeddings.unsqueeze(0)
        
        inv_covariance = torch.inverse(self.covariance_embeddings)
        
        mahalanobis_distances = torch.sqrt(torch.sum(
            torch.matmul(centered_features, inv_covariance) * centered_features,
            dim=1
        ))
        
        anomaly_map = mahalanobis_distances.cpu().numpy()
        
        original_height, original_width = image.shape[:2]
        feature_height, feature_width = features.shape[2], features.shape[3]
        
        num_patches_h = (feature_height - self.patch_size) // self.stride + 1
        num_patches_w = (feature_width - self.patch_size) // self.stride + 1
        
        anomaly_map = anomaly_map.reshape(num_patches_h, num_patches_w)
        
        anomaly_map_resized = cv2.resize(anomaly_map, (original_width, original_height))
        
        max_score = np.max(anomaly_map_resized)
        mean_score = np.mean(anomaly_map_resized)
        
        return anomaly_map_resized, max_score
    
    def predict(self, image: np.ndarray, threshold: float = 0.5) -> Dict:
        anomaly_map, max_score = self.compute_anomaly_score(image)
        
        is_anomaly = max_score > threshold
        
        return {
            'anomaly_map': anomaly_map,
            'max_score': float(max_score),
            'mean_score': float(np.mean(anomaly_map)),
            'is_anomaly': is_anomaly
        }
    
    def save_model(self, save_path: str) -> None:
        model_data = {
            'mean_embeddings': self.mean_embeddings.cpu() if self.mean_embeddings is not None else None,
            'covariance_embeddings': self.covariance_embeddings.cpu() if self.covariance_embeddings is not None else None,
            'backbone': self.backbone_name,
            'patch_size': self.patch_size,
            'stride': self.stride,
            'is_trained': self.is_trained
        }
        
        torch.save(model_data, save_path)
    
    def load_model(self, load_path: str) -> None:
        model_data = torch.load(load_path, map_location=self.device)
        
        self.mean_embeddings = model_data['mean_embeddings'].to(self.device) if model_data['mean_embeddings'] is not None else None
        self.covariance_embeddings = model_data['covariance_embeddings'].to(self.device) if model_data['covariance_embeddings'] is not None else None
        self.backbone_name = model_data['backbone']
        self.patch_size = model_data['patch_size']
        self.stride = model_data['stride']
        self.is_trained = model_data['is_trained']

class AnomalyDetector:
    def __init__(self):
        self.padim = PaDiM(
            backbone=app_config.app_config.get('anomaly_detection.backbone', 'resnet18'),
            patch_size=app_config.app_config.get('anomaly_detection.patch_size', 64),
            stride=app_config.app_config.get('anomaly_detection.stride', 32)
        )
        self.anomaly_types = app_config.app_config.get('anomaly_detection.anomaly_types', [
            '屏蔽罩缺失', '电池异常', '外壳异常', '主板异常', '螺丝缺失'
        ])
        self.confidence_threshold = app_config.app_config.get('anomaly_detection.confidence_threshold', 0.5)
        
    def train(self, normal_images: List[np.ndarray]) -> None:
        self.padim.train(normal_images)
    
    def detect(self, image: np.ndarray) -> Dict[str, float]:
        result = self.padim.predict(image, threshold=self.confidence_threshold)
        
        anomaly_scores = {}
        for anomaly_type in self.anomaly_types:
            if result['is_anomaly']:
                anomaly_scores[anomaly_type] = min(result['max_score'], 1.0)
            else:
                anomaly_scores[anomaly_type] = 0.0
        
        return anomaly_scores
    
    def detect_batch(self, images: List[np.ndarray]) -> List[Dict[str, float]]:
        results = []
        for image in images:
            anomaly_scores = self.detect(image)
            results.append(anomaly_scores)
        return results
    
    def save_model(self, save_path: str) -> None:
        self.padim.save_model(save_path)
    
    def load_model(self, load_path: str) -> None:
        self.padim.load_model(load_path)