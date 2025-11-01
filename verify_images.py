from pathlib import Path

def verify_plant_images():
    """Verify the images in plant folders"""
    
    base_path = Path("data/plant_images")
    
    print("🌿 Checking your plant images...")
    print("="*50)
    
    # Check base directory
    if not base_path.exists():
        print(f"❌ Directory not found: {base_path}")
        return
    
    # Check for subdirectories
    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    
    if subdirs:
        print(f"✅ Found {len(subdirs)} plant folders:\n")
        
        total_images = 0
        
        for folder in subdirs:
            # Count images in each folder
            images = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                images.extend(list(folder.glob(ext)))
            
            print(f"📁 {folder.name}/")
            print(f"   └── {len(images)} images")
            
            # Show first few image names
            if images:
                for img in images[:3]:
                    print(f"       - {img.name}")
                if len(images) > 3:
                    print(f"       ... and {len(images)-3} more")
            
            total_images += len(images)
            print()
        
        print("="*50)
        print(f"📊 Total: {total_images} images across {len(subdirs)} folders")
        print("\n✅ Your setup is perfect! Ready to build database.")
        
    else:
        # Check for images in root plant_images folder
        images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            images.extend(list(base_path.glob(ext)))
            images.extend(list(base_path.glob(f'**/{ext}')))
        
        if images:
            print(f"✅ Found {len(images)} images")
            for img in images[:5]:
                print(f"   - {img.relative_to(base_path)}")
        else:
            print("❌ No images found!")
    
    print("\n📝 Next: Run 'streamlit run app.py' and build the database")

if __name__ == "__main__":
    verify_plant_images()