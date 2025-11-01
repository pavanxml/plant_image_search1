import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from typing import List, Union

class PlantFeatureExtractor:
    """
    Extract features from plant images using pre-trained CNN models.
    """
    
    def __init__(self, model_name='resnet50', device=None):
        """
        Initialize the feature extractor.
        
        Args:
            model_name: Pre-trained model to use ('resnet50', 'efficientnet', 'vgg16')
            device: Torch device (cuda/cpu)
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        self.model, self.preprocess = self._load_model()
        
    def _load_model(self):
        """Load pre-trained model and remove the final classification layer."""
        if self.model_name == 'resnet50':
            # Updated: use weights parameter instead of pretrained
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            model = nn.Sequential(*list(model.children())[:-1])
            preprocess = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
        elif self.model_name == 'efficientnet':
            # Updated: use weights parameter
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            model.classifier = nn.Identity()
            preprocess = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
        elif self.model_name == 'vgg16':
            # Updated: use weights parameter
            model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            model.classifier = model.classifier[:-1]
            preprocess = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            raise ValueError(f"Model {self.model_name} not supported")
            
        model = model.to(self.device)
        model.eval()
        return model, preprocess
    
    def extract_features(self, image: Union[Image.Image, str, np.ndarray]) -> np.ndarray:
        """
        Extract features from a single image.
        
        Args:
            image: PIL Image, file path, or numpy array
            
        Returns:
            Feature vector as numpy array
        """
        # Handle different input types
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert('RGB')
        elif not isinstance(image, Image.Image):
            raise TypeError("Image must be PIL Image, file path, or numpy array")
            
        # Preprocess and extract features
        with torch.no_grad():
            input_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            features = self.model(input_tensor)
            features = features.squeeze().cpu().numpy()
            
        return features
    
    def extract_batch_features(self, images: List) -> np.ndarray:
        """
        Extract features from multiple images.
        
        Args:
            images: List of images (PIL Images, file paths, or numpy arrays)
            
        Returns:
            Feature matrix (n_images x feature_dim)
        """
        features = []
        for image in images:
            feat = self.extract_features(image)
            features.append(feat)
            
        return np.array(features)