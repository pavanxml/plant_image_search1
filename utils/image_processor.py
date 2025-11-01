
import cv2 # type: ignore
import numpy as np
from PIL import Image
from typing import Tuple, List
import matplotlib.pyplot as plt

class ImageProcessor:
    """
    Utilities for image preprocessing and augmentation.
    """
    
    @staticmethod
    def resize_image(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        """Resize image to specified size."""
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    
    @staticmethod
    def enhance_plant_features(image: np.ndarray) -> np.ndarray:
        """
        Enhance plant-specific features like leaves and flowers.
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel for better contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Enhance green channel (vegetation)
        a = cv2.add(a, 10)  # Shift towards green
        
        # Merge and convert back
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        
        return enhanced
    
    @staticmethod
    def extract_color_histogram(image: np.ndarray, bins: int = 32) -> np.ndarray:
        """
        Extract color histogram features.
        """
        hist_features = []
        
        # Calculate histogram for each channel
        for channel in range(3):
            hist = cv2.calcHist([image], [channel], None, [bins], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            hist_features.extend(hist)
            
        return np.array(hist_features)
    
    @staticmethod
    def detect_leaves(image: np.ndarray) -> np.ndarray:
        """
        Detect and segment leaves in plant images.
        """
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Define range for green color (leaves)
        lower_green = np.array([25, 40, 40])
        upper_green = np.array([85, 255, 255])
        
        # Create mask
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Apply morphological operations
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Apply mask to image
        result = cv2.bitwise_and(image, image, mask=mask)
        
        return result