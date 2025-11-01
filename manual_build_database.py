import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.feature_extractor import PlantFeatureExtractor
from utils.database import PlantImageDatabase
import numpy as np
from PIL import Image

def build_database_manually():
    """Manually build the database"""
    
    print("🔨 Building database manually...")
    
    # Initialize components
    print("Loading feature extractor...")
    extractor = PlantFeatureExtractor(model_name='resnet50')
    
    print("Initializing database...")
    database = PlantImageDatabase(feature_dim=2048)
    
    # Find all images
    base_path = Path("data/plant_images")
    image_paths = []
    
    # Get images from subfolders (rose/, sunflower/)
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_paths.extend(list(base_path.glob(f'**/{ext}')))
    
    if not image_paths:
        print("❌ No images found!")
        return
    
    print(f"Found {len(image_paths)} images")
    
    # Extract features
    features = []
    valid_paths = []
    
    for i, img_path in enumerate(image_paths):
        try:
            print(f"Processing ({i+1}/{len(image_paths)}): {img_path.parent.name}/{img_path.name}")
            
            # Extract features
            feat = extractor.extract_features(str(img_path))
            features.append(feat)
            valid_paths.append(str(img_path))
            
        except Exception as e:
            print(f"  ⚠️ Error with {img_path.name}: {e}")
            continue
    
    if features:
        # Add to database
        print("\nAdding to database...")
        features_array = np.array(features)
        database.add_images(features_array, valid_paths)
        
        # Save database
        print("Saving database...")
        os.makedirs('data/database', exist_ok=True)
        database.save('data/database')
        
        print(f"\n✅ Database built successfully!")
        print(f"   - Total images: {len(valid_paths)}")
        print(f"   - Feature dimension: {features_array.shape}")
        print(f"   - Database saved to: data/database/")
        
        # Show breakdown by folder
        folder_counts = {}
        for path in valid_paths:
            folder = Path(path).parent.name
            folder_counts[folder] = folder_counts.get(folder, 0) + 1
        
        print(f"\n📊 Images by folder:")
        for folder, count in folder_counts.items():
            print(f"   - {folder}: {count} images")
    else:
        print("❌ No features could be extracted")

if __name__ == "__main__":
    build_database_manually()