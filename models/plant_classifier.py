import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
from typing import Dict, List

class PlantClassifier:
    """
    Classify plants into different species/categories.
    """
    
    def __init__(self, num_classes: int = 100, model_path: str = None):
        """
        Initialize plant classifier.
        
        Args:
            num_classes: Number of plant classes
            model_path: Path to pre-trained model weights
        """
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._build_model()
        
        if model_path:
            self.load_model(model_path)
            
        # Plant categories (example)
        self.categories = {
            0: 'Rose', 1: 'Sunflower', 2: 'Tulip', 3: 'Daisy', 4: 'Dandelion',
            5: 'Orchid', 6: 'Lily', 7: 'Cactus', 8: 'Fern', 9: 'Bamboo',
            # Add more categories as needed
        }
        
    def _build_model(self):
        """Build classification model."""
        # Using ResNet50 as backbone
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        
        # Freeze early layers
        for param in model.parameters():
            param.requires_grad = False
            
        # Replace final layer
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, self.num_classes)
        )
        
        model = model.to(self.device)
        return model
    
    def predict(self, features: np.ndarray) -> Dict:
        """
        Predict plant class from features.
        
        Args:
            features: Feature vector or image tensor
            
        Returns:
            Dictionary with predictions and confidence scores
        """
        self.model.eval()
        
        with torch.no_grad():
            if isinstance(features, np.ndarray):
                features = torch.from_numpy(features).float()
                
            if len(features.shape) == 1:
                features = features.unsqueeze(0)
                
            features = features.to(self.device)
            outputs = self.model(features)
            probabilities = F.softmax(outputs, dim=1)
            
            # Get top-5 predictions
            top5_prob, top5_idx = torch.topk(probabilities, 5)
            
        results = {
            'top_prediction': self.categories.get(top5_idx[0, 0].item(), 'Unknown'),
            'confidence': top5_prob[0, 0].item(),
            'top5': [
                {
                    'class': self.categories.get(idx.item(), 'Unknown'),
                    'confidence': prob.item()
                }
                for idx, prob in zip(top5_idx[0], top5_prob[0])
            ]
        }
        
        return results
    
    def train_model(self, train_loader, val_loader, epochs: int = 10):
        """
        Train the classification model.
        """
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.fc.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            scheduler.step()
            
            print(f'Epoch [{epoch+1}/{epochs}]')
            print(f'Train Loss: {train_loss/len(train_loader):.4f}, '
                  f'Train Acc: {100*correct/total:.2f}%')
            print(f'Val Loss: {val_loss/len(val_loader):.4f}, '
                  f'Val Acc: {100*val_correct/val_total:.2f}%')
    
    def save_model(self, path: str):
        """Save model weights."""
        torch.save(self.model.state_dict(), path)
    
    def load_model(self, path: str):
        """Load model weights."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))