import asyncio
import aiohttp
import os
from pathlib import Path
from typing import List, Dict, Optional, Callable
from urllib.parse import urlparse
import hashlib
import app_config
from tqdm import tqdm

class ImageDownloader:
    def __init__(self):
        self.timeout = app_config.app_config.get('download.timeout', 30)
        self.max_retries = app_config.app_config.get('download.max_retries', 3)
        self.chunk_size = app_config.app_config.get('download.chunk_size', 8192)
        self.download_dir = Path(app_config.app_config.get('data.cache_dir', 'cache'))
        self.download_dir.mkdir(parents=True, exist_ok=True)
        
    def _get_filename_from_url(self, url: str) -> str:
        parsed = urlparse(url)
        filename = os.path.basename(parsed.path)
        
        if not filename or '.' not in filename:
            filename = hashlib.md5(url.encode()).hexdigest() + '.png'
        
        return filename
    
    def _get_file_path(self, url: str) -> Path:
        filename = self._get_filename_from_url(url)
        return self.download_dir / filename
    
    async def download_single(self, session: aiohttp.ClientSession, url: str, 
                             progress_callback: Optional[Callable] = None) -> Dict:
        file_path = self._get_file_path(url)
        
        if file_path.exists():
            return {
                'url': url,
                'path': str(file_path),
                'success': True,
                'cached': True,
                'error': None
            }
        
        for attempt in range(self.max_retries):
            try:
                async with session.get(url, timeout=self.timeout) as response:
                    if response.status == 200:
                        total_size = int(response.headers.get('content-length', 0))
                        downloaded_size = 0
                        
                        with open(file_path, 'wb') as f:
                            async for chunk in response.content.iter_chunked(self.chunk_size):
                                f.write(chunk)
                                downloaded_size += len(chunk)
                                
                                if progress_callback and total_size > 0:
                                    progress_callback(downloaded_size, total_size)
                        
                        return {
                            'url': url,
                            'path': str(file_path),
                            'success': True,
                            'cached': False,
                            'error': None
                        }
                    else:
                        raise Exception(f"HTTP {response.status}")
                        
            except Exception as e:
                if attempt == self.max_retries - 1:
                    return {
                        'url': url,
                        'path': None,
                        'success': False,
                        'cached': False,
                        'error': str(e)
                    }
                await asyncio.sleep(1)
        
        return {
            'url': url,
            'path': None,
            'success': False,
            'cached': False,
            'error': 'Max retries exceeded'
        }
    
    async def download_batch(self, urls: List[str], 
                            progress_callback: Optional[Callable] = None) -> List[Dict]:
        connector = aiohttp.TCPConnector(limit=10)
        
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = []
            for url in urls:
                task = self.download_single(session, url, progress_callback)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks)
        
        return results
    
    def download_batch_sync(self, urls: List[str], 
                            progress_callback: Optional[Callable] = None) -> List[Dict]:
        return asyncio.run(self.download_batch(urls, progress_callback))

class DetectionEngine:
    def __init__(self):
        from component_detector import ComponentDetector
        from orientation_recognizer import AutoRotator
        from anomaly_detector import AnomalyDetector
        
        self.component_detector = ComponentDetector()
        self.auto_rotator = AutoRotator()
        self.anomaly_detector = AnomalyDetector()
        
        self.max_concurrent = app_config.app_config.get('web.max_concurrent_tasks', 4)
        
    def detect_single(self, image_path: str) -> Dict:
        import cv2
        from image_processing import load_image
        
        try:
            image = load_image(image_path)
            
            detections = self.component_detector.detect(image)
            
            rotated_image, rotation, orientation_confidence = self.auto_rotator.process_image(
                image, detections
            )
            
            anomaly_scores = self.anomaly_detector.detect(rotated_image)
            
            filtered_anomalies = {
                k: v for k, v in anomaly_scores.items() 
                if v >= app_config.app_config.get('anomaly_detection.confidence_threshold', 0.5)
            }
            
            return {
                'image_path': image_path,
                'success': True,
                'components': detections,
                'rotation': rotation,
                'orientation_confidence': orientation_confidence,
                'anomaly_scores': anomaly_scores,
                'detected_anomalies': filtered_anomalies,
                'error': None
            }
            
        except Exception as e:
            return {
                'image_path': image_path,
                'success': False,
                'components': [],
                'rotation': 0,
                'orientation_confidence': 0.0,
                'anomaly_scores': {},
                'detected_anomalies': {},
                'error': str(e)
            }
    
    def detect_batch(self, image_paths: List[str], 
                    progress_callback: Optional[Callable] = None) -> List[Dict]:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        results = []
        
        with ThreadPoolExecutor(max_workers=self.max_concurrent) as executor:
            future_to_path = {
                executor.submit(self.detect_single, path): path 
                for path in image_paths
            }
            
            completed = 0
            for future in as_completed(future_to_path):
                result = future.result()
                results.append(result)
                completed += 1
                
                if progress_callback:
                    progress_callback(completed, len(image_paths))
        
        return results
    
    def detect_from_urls(self, urls: List[str], 
                        progress_callback: Optional[Callable] = None) -> List[Dict]:
        downloader = ImageDownloader()
        
        def download_progress(downloaded, total):
            if progress_callback:
                progress_callback(0, len(urls), f"下载中: {downloaded}/{total}")
        
        download_results = downloader.download_batch_sync(urls, download_progress)
        
        image_paths = []
        for result in download_results:
            if result['success'] and result['path']:
                image_paths.append(result['path'])
        
        def detection_progress(completed, total):
            if progress_callback:
                progress_callback(completed, total, "检测中")
        
        detection_results = self.detect_batch(image_paths, detection_progress)
        
        combined_results = []
        for download_result, detection_result in zip(download_results, detection_results):
            combined_results.append({
                'url': download_result['url'],
                'download_success': download_result['success'],
                'download_error': download_result['error'],
                'detection_success': detection_result['success'],
                'components': detection_result['components'],
                'rotation': detection_result['rotation'],
                'orientation_confidence': detection_result['orientation_confidence'],
                'anomaly_scores': detection_result['anomaly_scores'],
                'detected_anomalies': detection_result['detected_anomalies'],
                'detection_error': detection_result['error']
            })
        
        return combined_results

class TaskManager:
    def __init__(self):
        self.engine = DetectionEngine()
        self.tasks = {}
        self.task_counter = 0
        
    def create_task(self, urls: List[str]) -> str:
        task_id = f"task_{self.task_counter}"
        self.task_counter += 1
        
        self.tasks[task_id] = {
            'status': 'pending',
            'urls': urls,
            'results': [],
            'progress': 0,
            'total': len(urls),
            'error': None
        }
        
        return task_id
    
    def execute_task(self, task_id: str, progress_callback: Optional[Callable] = None) -> None:
        if task_id not in self.tasks:
            raise ValueError(f"任务不存在: {task_id}")
        
        task = self.tasks[task_id]
        task['status'] = 'running'
        
        try:
            def progress_update(current, total, message=""):
                task['progress'] = current
                if progress_callback:
                    progress_callback(task_id, current, total, message)
            
            results = self.engine.detect_from_urls(task['urls'], progress_update)
            
            task['results'] = results
            task['status'] = 'completed'
            
        except Exception as e:
            task['status'] = 'failed'
            task['error'] = str(e)
    
    def get_task_status(self, task_id: str) -> Dict:
        if task_id not in self.tasks:
            raise ValueError(f"任务不存在: {task_id}")
        
        task = self.tasks[task_id]
        return {
            'task_id': task_id,
            'status': task['status'],
            'progress': task['progress'],
            'total': task['total'],
            'error': task['error']
        }
    
    def get_task_results(self, task_id: str) -> List[Dict]:
        if task_id not in self.tasks:
            raise ValueError(f"任务不存在: {task_id}")
        
        return self.tasks[task_id]['results']