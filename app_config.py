import yaml
import os
from pathlib import Path

class AppConfig:
    def __init__(self, config_path="config.yaml"):
        self.config_path = config_path
        self.config = self.load_config()
        
    def load_config(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        else:
            return self.get_default_config()
    
    def get_default_config(self):
        return {
            'image': {
                'original_height': 4525,
                'original_width': 2108,
                'target_height': 1024,
                'target_width': 512,
                'channels': 1
            },
            'component_detection': {
                'model_type': 'yolov8n',
                'classes': ['主板', '电池', '摄像头', '尾插小板'],
                'confidence_threshold': 0.5,
                'nms_threshold': 0.5
            },
            'anomaly_detection': {
                'model_type': 'padim',
                'backbone': 'resnet18',
                'patch_size': 64,
                'stride': 32,
                'anomaly_types': ['屏蔽罩缺失', '电池异常', '外壳异常', '主板异常', '螺丝缺失'],
                'confidence_threshold': 0.5
            },
            'training': {
                'batch_size': 8,
                'learning_rate': 0.001,
                'epochs': 100,
                'early_stopping_patience': 10,
                'num_workers': 4
            },
            'data': {
                'train_dir': 'data/train',
                'test_dir': 'data/test',
                'annotation_dir': 'data/annotations',
                'model_dir': 'models',
                'cache_dir': 'cache',
                'history_dir': 'history'
            },
            'inference': {
                'device': 'cpu',
                'num_workers': 2,
                'batch_size': 1
            },
            'web': {
                'host': '0.0.0.0',
                'port': 5000,
                'debug': False,
                'max_concurrent_tasks': 4
            },
            'download': {
                'timeout': 30,
                'max_retries': 3,
                'chunk_size': 8192
            }
        }
    
    def save_config(self):
        with open(self.config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, allow_unicode=True, default_flow_style=False)
    
    def get(self, key, default=None):
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    def set(self, key, value):
        keys = key.split('.')
        config = self.config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        config[keys[-1]] = value
        self.save_config()
    
    def create_directories(self):
        for key in ['train_dir', 'test_dir', 'annotation_dir', 'model_dir', 'cache_dir', 'history_dir']:
            dir_path = self.get(f'data.{key}')
            if dir_path:
                Path(dir_path).mkdir(parents=True, exist_ok=True)

app_config = AppConfig()
app_config.create_directories()