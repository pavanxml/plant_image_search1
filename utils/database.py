import faiss # type: ignore
import numpy as np
import pickle
import json
from pathlib import Path
from typing import List, Dict, Tuple
import os

class PlantImageDatabase:
    """
    Manage plant image database with FAISS for similarity search.
    """
    
    def __init__(self, feature_dim: int = 2048):
        """
        Initialize the database.
        
        Args:
            feature_dim: Dimension of feature vectors
        """
        self.feature_dim = feature_dim
        self.index = None
        self.image_paths = []
        self.metadata = []
        self.init_index()
        
    def init_index(self):
        """Initialize FAISS index for similarity search."""
        # Using L2 distance for similarity
        self.index = faiss.IndexFlatL2(self.feature_dim)
        # For faster search on large datasets, use:
        # self.index = faiss.IndexIVFFlat(quantizer, self.feature_dim, n_clusters)
        
    def add_images(self, features: np.ndarray, image_paths: List[str], 
                   metadata: List[Dict] = None):
        """
        Add images to the database.
        
        Args:
            features: Feature matrix (n_images x feature_dim)
            image_paths: List of image file paths
            metadata: Optional metadata for each image
        """
        # Normalize features for better similarity search
        features = features.astype('float32')
        faiss.normalize_L2(features)
        
        # Add to index
        self.index.add(features)
        self.image_paths.extend(image_paths)
        
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{}] * len(image_paths))
            
    def search(self, query_features: np.ndarray, k: int = 5) -> Tuple[List[str], List[float]]:
        """
        Search for similar images.
        
        Args:
            query_features: Query feature vector
            k: Number of results to return
            
        Returns:
            Tuple of (image_paths, distances)
        """
        if len(query_features.shape) == 1:
            query_features = query_features.reshape(1, -1)
            
        # Normalize query features
        query_features = query_features.astype('float32')
        faiss.normalize_L2(query_features)
        
        # Search
        distances, indices = self.index.search(query_features, k)
        
        # Get corresponding image paths
        result_paths = [self.image_paths[idx] for idx in indices[0]]
        result_distances = distances[0].tolist()
        
        return result_paths, result_distances
    
    def save(self, save_dir: str):
        """Save database to disk."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(save_path / 'index.faiss'))
        
        # Save metadata
        with open(save_path / 'metadata.pkl', 'wb') as f:
            pickle.dump({
                'image_paths': self.image_paths,
                'metadata': self.metadata,
                'feature_dim': self.feature_dim
            }, f)
            
    def load(self, save_dir: str):
        """Load database from disk."""
        save_path = Path(save_dir)
        
        # Load FAISS index
        self.index = faiss.read_index(str(save_path / 'index.faiss'))
        
        # Load metadata
        with open(save_path / 'metadata.pkl', 'rb') as f:
            data = pickle.load(f)
            self.image_paths = data['image_paths']
            self.metadata = data['metadata']
            self.feature_dim = data['feature_dim']