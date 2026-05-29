import cv2
import numpy as np
from typing import Tuple, Optional
import app_config


DEFAULT_WORKBENCH_PARAMS = {
    "window_level": 132.0,
    "window_width": 218.0,
    "gamma": 0.92,
    "clahe_clip": 2.8,
    "clahe_grid": 8,
    "sharpen_amount": 1.4,
    "detail_radius": 1.6,
    "highlight_protect": 0.67,
    "shadow_lift": 0.48,
    "denoise_strength": 0.22,
}


WORKBENCH_PARAM_SPECS = {
    "window_level": {"min": 0.0, "max": 255.0},
    "window_width": {"min": 1.0, "max": 255.0},
    "gamma": {"min": 0.3, "max": 3.0},
    "clahe_clip": {"min": 0.1, "max": 8.0},
    "clahe_grid": {"min": 2, "max": 32},
    "sharpen_amount": {"min": 0.0, "max": 3.0},
    "detail_radius": {"min": 0.5, "max": 5.0},
    "highlight_protect": {"min": 0.0, "max": 1.0},
    "shadow_lift": {"min": 0.0, "max": 1.0},
    "denoise_strength": {"min": 0.0, "max": 1.0},
}


def clamp_workbench_params(overrides=None):
    params = dict(DEFAULT_WORKBENCH_PARAMS)
    if overrides:
        params.update(overrides)

    clamped = {}
    for key, default_value in DEFAULT_WORKBENCH_PARAMS.items():
        raw_value = params.get(key, default_value)
        spec = WORKBENCH_PARAM_SPECS[key]

        try:
            numeric_value = float(raw_value)
        except (TypeError, ValueError):
            numeric_value = float(default_value)

        numeric_value = max(spec["min"], min(spec["max"], numeric_value))

        if key == "clahe_grid":
            numeric_value = int(round(numeric_value))
            if numeric_value % 2 != 0:
                numeric_value += 1
            numeric_value = max(spec["min"], min(spec["max"], numeric_value))

        clamped[key] = numeric_value

    return clamped


class XrayWorkbenchProcessor:
    def process_preview(self, image: np.ndarray, params=None) -> np.ndarray:
        gray = image
        if len(gray.shape) == 3 and gray.shape[2] == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

        float_image = gray.astype(np.float32)
        clamped = clamp_workbench_params(params)

        windowed = self._apply_window(float_image, clamped)
        gamma_adjusted = self._apply_gamma_and_shadow(windowed, clamped)
        clahe_enhanced = self._apply_clahe(gamma_adjusted, clamped)
        protected = self._apply_highlight_protect(clahe_enhanced, gamma_adjusted, clamped)
        sharpened = self._apply_sharpen(protected, clamped)
        denoised = self._apply_denoise(sharpened, clamped)

        return np.clip(denoised * 255.0, 0, 255).astype(np.uint8)

    def _apply_window(self, image: np.ndarray, params) -> np.ndarray:
        lower = params["window_level"] - (params["window_width"] / 2.0)
        upper = params["window_level"] + (params["window_width"] / 2.0)
        windowed = np.clip((image - lower) / max(upper - lower, 1.0), 0.0, 1.0)
        return windowed

    def _apply_gamma_and_shadow(self, image: np.ndarray, params) -> np.ndarray:
        gamma = params["gamma"]
        adjusted = np.power(image, gamma)
        shadow_lift = params["shadow_lift"]
        if shadow_lift > 0:
            shadow_mask = 1.0 - adjusted
            adjusted = np.clip(adjusted + (shadow_mask * shadow_lift * 0.25), 0.0, 1.0)
        return adjusted

    def _apply_clahe(self, image: np.ndarray, params) -> np.ndarray:
        clahe = cv2.createCLAHE(
            clipLimit=params["clahe_clip"],
            tileGridSize=(int(params["clahe_grid"]), int(params["clahe_grid"])),
        )
        enhanced = clahe.apply(np.clip(image * 255.0, 0, 255).astype(np.uint8))
        return enhanced.astype(np.float32) / 255.0

    def _apply_highlight_protect(self, image: np.ndarray, reference: np.ndarray, params) -> np.ndarray:
        protect = params["highlight_protect"]
        if protect <= 0:
            return image

        highlight_mask = np.clip((reference - 0.55) / 0.45, 0.0, 1.0)
        blend = protect * highlight_mask
        return np.clip((image * (1.0 - blend)) + (reference * blend), 0.0, 1.0)

    def _apply_sharpen(self, image: np.ndarray, params) -> np.ndarray:
        sigma = max(params["detail_radius"], 0.1)
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
        amount = params["sharpen_amount"]
        sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
        return np.clip(sharpened, 0.0, 1.0)

    def _apply_denoise(self, image: np.ndarray, params) -> np.ndarray:
        strength = params["denoise_strength"]
        if strength <= 0:
            return image

        sigma = 0.3 + (strength * 1.2)
        denoised = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return np.clip((image * (1.0 - strength)) + (denoised * strength), 0.0, 1.0)

class ImagePreprocessor:
    def __init__(self):
        self.target_height = app_config.app_config.get('image.target_height', 1024)
        self.target_width = app_config.app_config.get('image.target_width', 512)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
    def enhance_brightness(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        enhanced = self.clahe.apply(image)
        return enhanced
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.float32:
            image = image.astype(np.float32)
        
        image = image / 255.0
        return image
    
    def resize(self, image: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        if target_size is None:
            target_size = (self.target_width, self.target_height)
        
        resized = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
        return resized
    
    def denoise(self, image: np.ndarray) -> np.ndarray:
        denoised = cv2.GaussianBlur(image, (3, 3), 0)
        return denoised
    
    def preprocess(self, image: np.ndarray, enhance: bool = True, 
                   resize: bool = True, normalize: bool = True) -> np.ndarray:
        if enhance:
            image = self.enhance_brightness(image)
        
        if resize:
            image = self.resize(image)
        
        if normalize:
            image = self.normalize(image)
        
        return image
    
    def preprocess_for_detection(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        image = self.resize(image, (640, 640))
        return image
    
    def preprocess_for_anomaly(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        image = self.enhance_brightness(image)
        image = self.resize(image)
        image = self.normalize(image)
        
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=0)
        
        return image

class ImageRotator:
    @staticmethod
    def rotate_180(image: np.ndarray) -> np.ndarray:
        return cv2.rotate(image, cv2.ROTATE_180)
    
    @staticmethod
    def rotate_90_clockwise(image: np.ndarray) -> np.ndarray:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    
    @staticmethod
    def rotate_90_counterclockwise(image: np.ndarray) -> np.ndarray:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    
    @staticmethod
    def rotate(image: np.ndarray, angle: int) -> np.ndarray:
        if angle == 90:
            return ImageRotator.rotate_90_clockwise(image)
        elif angle == 180:
            return ImageRotator.rotate_180(image)
        elif angle == 270:
            return ImageRotator.rotate_90_counterclockwise(image)
        else:
            return image

def load_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot load image: {image_path}")
    return image

def save_image(image: np.ndarray, save_path: str) -> None:
    if image.dtype == np.float32 or image.dtype == np.float64:
        image = (image * 255).astype(np.uint8)
    
    cv2.imwrite(save_path, image)
