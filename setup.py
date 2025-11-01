"""
Setup script for Plant Image Search Application
"""

import os
import subprocess
import sys
from pathlib import Path

def setup_environment():
    """Set up the application environment."""
    print("🌿 Setting up Plant Image Search Application...")
    
    # Create necessary directories
    directories = [
        'data/plant_images',
        'data/database',
        'models/saved_models',
        'logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    # Install requirements
    print("\n📦 Installing requirements...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    
    # Download sample data (optional)
    print("\n📥 Setting up sample data...")
    # You can add code here to download sample plant images
    
    print("\n✅ Setup complete!")
    print("\nTo run the application:")
    print("  streamlit run app.py")

if __name__ == "__main__":
    setup_environment()