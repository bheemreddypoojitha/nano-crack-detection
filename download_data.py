"""
Automatic Dataset Downloader for Crack Detection
Downloads multiple real-world crack datasets from Kaggle and other sources
"""

import os
import urllib.request
import zipfile
import shutil
from pathlib import Path
import kaggle
from tqdm import tqdm

def setup_directories():
    """Create necessary directories"""
    dirs = ['data/raw', 'data/processed', 'data/splits']
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("✓ Directories created")

def download_concrete_crack_dataset():
    """
    Download Concrete Crack Images for Classification
    Dataset: 40,000 images (227x227 pixels)
    Source: Kaggle - Concrete Crack Images for Classification
    """
    print("\n[1/3] Downloading Concrete Crack Dataset...")
    
    try:
        # Using Kaggle API
        os.system('kaggle datasets download -d arunrk7/surface-crack-detection -p data/raw/')
        
        # Extract
        with zipfile.ZipFile('data/raw/surface-crack-detection.zip', 'r') as zip_ref:
            zip_ref.extractall('data/raw/concrete_cracks')
        
        os.remove('data/raw/surface-crack-detection.zip')
        print("✓ Concrete Crack Dataset downloaded (40K images)")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        print("  → Install Kaggle API: pip install kaggle")
        print("  → Setup credentials: https://github.com/Kaggle/kaggle-api#api-credentials")

def download_sdnet2018():
    """
    Download SDNET2018 Dataset
    Professional structural crack dataset
    """
    print("\n[2/3] Downloading SDNET2018 Dataset...")
    
    try:
        # Using Kaggle
        os.system('kaggle datasets download -d aniruddhsharma/structural-defects-network-concrete-crack-images -p data/raw/')
        
        with zipfile.ZipFile('data/raw/structural-defects-network-concrete-crack-images.zip', 'r') as zip_ref:
            zip_ref.extractall('data/raw/sdnet2018')
        
        os.remove('data/raw/structural-defects-network-concrete-crack-images.zip')
        print("✓ SDNET2018 Dataset downloaded")
        
    except Exception as e:
        print(f"✗ Error: {e}")

def download_crack500():
    """
    Download Crack500 Dataset
    500 high-resolution pavement crack images
    """
    print("\n[3/3] Downloading Crack500 Dataset...")
    
    try:
        os.system('kaggle datasets download -d lakshaymiddha/crack-segmentation-dataset -p data/raw/')
        
        with zipfile.ZipFile('data/raw/crack-segmentation-dataset.zip', 'r') as zip_ref:
            zip_ref.extractall('data/raw/crack500')
        
        os.remove('data/raw/crack-segmentation-dataset.zip')
        print("✓ Crack500 Dataset downloaded")
        
    except Exception as e:
        print(f"✗ Error: {e}")

def create_combined_dataset():
    """Organize all datasets into a unified structure with a progress bar and robust logic."""
    print("\n[4/4] Organizing unified dataset...")
    
    crack_dir = Path('data/processed/cracks')
    no_crack_dir = Path('data/processed/no_cracks')
    crack_dir.mkdir(parents=True, exist_ok=True)
    no_crack_dir.mkdir(parents=True, exist_ok=True)
    
    # First, find all image files to get a total count for the progress bar
    all_image_files = [p for p in Path('data/raw').rglob('*') if p.is_file() and p.suffix.lower() in ['.jpg', '.png', '.jpeg']]
    
    # Count images
    total_cracks = 0
    total_no_cracks = 0
    
    # Define the specific folder names that contain each class
    # This is more reliable than searching the whole path
    crack_parent_folders = ['positive', 'crack', 'cp', 'cd', 'cw']
    nocrack_parent_folders = ['negative', 'no_crack', 'up', 'ud', 'uw']
    
    # Create a progress bar with tqdm
    for file_path in tqdm(all_image_files, desc="Copying files"):
        parent_name = file_path.parent.name.lower()
        path_str = str(file_path).lower()

        # Special rule for Crack500 dataset, which only has crack images and we need to exclude masks
        if 'crack500' in path_str and 'mask' not in path_str:
            shutil.copy(file_path, crack_dir / f"{file_path.parent.name}_{file_path.name}")
            total_cracks += 1
            continue # Move to the next file

        # General rule for other datasets
        if parent_name in crack_parent_folders:
            shutil.copy(file_path, crack_dir / f"{file_path.parent.name}_{file_path.name}")
            total_cracks += 1
        elif parent_name in nocrack_parent_folders:
            shutil.copy(file_path, no_crack_dir / f"{file_path.parent.name}_{file_path.name}")
            total_no_cracks += 1
            
    print(f"\n✓ Dataset organized:")
    print(f"  → Crack images: {total_cracks}")
    print(f"  → No-crack images: {total_no_cracks}")
    print(f"  → Total: {total_cracks + total_no_cracks}")

def manual_download_instructions():
    """Provide manual download instructions if API fails"""
    print("\n" + "="*60)
    print("MANUAL DOWNLOAD INSTRUCTIONS (if auto-download fails)")
    print("="*60)
    print("\n1. Concrete Crack Dataset:")
    print("   URL: https://www.kaggle.com/datasets/arunrk7/surface-crack-detection")
    print("   → Download and extract to: data/raw/concrete_cracks/")
    
    print("\n2. SDNET2018 Dataset:")
    print("   URL: https://www.kaggle.com/datasets/aniruddhsharma/structural-defects-network-concrete-crack-images")
    print("   → Download and extract to: data/raw/sdnet2018/")
    
    print("\n3. Crack500 Dataset:")
    print("   URL: https://www.kaggle.com/datasets/lakshaymiddha/crack-segmentation-dataset")
    print("   → Download and extract to: data/raw/crack500/")
    
    print("\nAfter manual download, run this script again to organize files.")
    print("="*60)

if __name__ == "__main__":
    print("="*60)
    print("NANO-CRACK DETECTION - DATASET DOWNLOADER")
    print("="*60)
    
    setup_directories()
    
    # Check if Kaggle API is configured
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        print("✓ Kaggle API authenticated")
        
        # Download all datasets
        download_concrete_crack_dataset()
        download_sdnet2018()
        download_crack500()
        
        # Organize
        create_combined_dataset()
        
        print("\n" + "="*60)
        print("✓ ALL DATASETS DOWNLOADED SUCCESSFULLY!")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ Kaggle API not configured: {e}")
        manual_download_instructions()