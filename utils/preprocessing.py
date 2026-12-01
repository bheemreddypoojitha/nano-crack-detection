"""
Data preprocessing utilities
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil
from tqdm import tqdm
import json

def load_and_preprocess_image(image_path, target_size=(256, 256)):
    """Load and preprocess a single image"""
    
    # Read image
    img = cv2.imread(str(image_path))
    
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    
    return img


def create_train_val_test_splits(data_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Create train/val/test splits from processed data
    """
    
    print("\n" + "="*60)
    print("Creating Train/Val/Test Splits")
    print("="*60)
    
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    
    # Get all crack and no-crack images
    crack_images = list((data_dir / 'cracks').glob('*'))
    no_crack_images = list((data_dir / 'no_cracks').glob('*'))
    
    # Filter valid images
    crack_images = [img for img in crack_images if img.suffix.lower() in ['.jpg', '.png', '.jpeg']]
    no_crack_images = [img for img in no_crack_images if img.suffix.lower() in ['.jpg', '.png', '.jpeg']]
    
    print(f"\nTotal crack images: {len(crack_images)}")
    print(f"Total no-crack images: {len(no_crack_images)}")
    
    # Split crack images
    crack_train, crack_temp = train_test_split(crack_images, train_size=train_ratio, random_state=seed)
    crack_val, crack_test = train_test_split(crack_temp, train_size=val_ratio/(val_ratio+test_ratio), random_state=seed)
    
    # Split no-crack images
    no_crack_train, no_crack_temp = train_test_split(no_crack_images, train_size=train_ratio, random_state=seed)
    no_crack_val, no_crack_test = train_test_split(no_crack_temp, train_size=val_ratio/(val_ratio+test_ratio), random_state=seed)
    
    # Create split directories
    splits = {
        'train': crack_train + no_crack_train,
        'val': crack_val + no_crack_val,
        'test': crack_test + no_crack_test
    }
    
    split_info = {}
    
    for split_name, images in splits.items():
        split_dir = output_dir / split_name
        crack_dir = split_dir / 'crack'
        no_crack_dir = split_dir / 'no_crack'
        
        crack_dir.mkdir(parents=True, exist_ok=True)
        no_crack_dir.mkdir(parents=True, exist_ok=True)
        
        crack_count = 0
        no_crack_count = 0
        
        print(f"\nCopying {split_name} split...")
        for img_path in tqdm(images):
            # Determine if crack or no_crack
            if 'crack' in str(img_path.parent).lower() and 'no' not in str(img_path.parent).lower():
                dest = crack_dir / img_path.name
                shutil.copy(img_path, dest)
                crack_count += 1
            else:
                dest = no_crack_dir / img_path.name
                shutil.copy(img_path, dest)
                no_crack_count += 1
        
        split_info[split_name] = {
            'crack': crack_count,
            'no_crack': no_crack_count,
            'total': crack_count + no_crack_count
        }
        
        print(f"  ✓ {split_name}: {crack_count} cracks, {no_crack_count} no-cracks")
    
    # Save split info
    with open(output_dir / 'split_info.json', 'w') as f:
        json.dump(split_info, f, indent=4)
    
    print("\n" + "="*60)
    print("✓ Splits created successfully!")
    print("="*60)
    
    return split_info


def normalize_image(image):
    """Normalize image to [0, 1] range"""
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    return image.astype(np.float32)


def denormalize_image(image):
    """Convert normalized image back to uint8"""
    return (image * 255).astype(np.uint8)


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
    
    if len(image.shape) == 3:
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l = clahe.apply(l)
        
        # Merge and convert back
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        enhanced = clahe.apply(image)
    
    return enhanced


def remove_noise(image, method='bilateral', **kwargs):
    """
    Remove noise from image
    
    Args:
        image: Input image
        method: 'bilateral', 'gaussian', 'median', 'nlm'
    """
    
    if method == 'bilateral':
        d = kwargs.get('d', 9)
        sigma_color = kwargs.get('sigma_color', 75)
        sigma_space = kwargs.get('sigma_space', 75)
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    elif method == 'gaussian':
        ksize = kwargs.get('ksize', (5, 5))
        sigma = kwargs.get('sigma', 0)
        return cv2.GaussianBlur(image, ksize, sigma)
    
    elif method == 'median':
        ksize = kwargs.get('ksize', 5)
        return cv2.medianBlur(image, ksize)
    
    elif method == 'nlm':
        h = kwargs.get('h', 10)
        template_window_size = kwargs.get('template_window_size', 7)
        search_window_size = kwargs.get('search_window_size', 21)
        return cv2.fastNlMeansDenoisingColored(image, None, h, h, 
                                               template_window_size, 
                                               search_window_size)
    
    return image


def sharpen_image(image, kernel_type='laplacian'):
    """Sharpen image to enhance crack edges"""
    
    if kernel_type == 'laplacian':
        kernel = np.array([[0, -1, 0],
                          [-1, 5, -1],
                          [0, -1, 0]])
    elif kernel_type == 'strong':
        kernel = np.array([[-1, -1, -1],
                          [-1, 9, -1],
                          [-1, -1, -1]])
    else:
        kernel = np.array([[0, -1, 0],
                          [-1, 5, -1],
                          [0, -1, 0]])
    
    sharpened = cv2.filter2D(image, -1, kernel)
    return sharpened


def preprocess_pipeline(image, config):
    """
    Complete preprocessing pipeline
    """
    
    # Step 1: Resize
    image = cv2.resize(image, (config.IMG_SIZE, config.IMG_SIZE), 
                      interpolation=cv2.INTER_AREA)
    
    # Step 2: Denoise
    image = remove_noise(image, method='bilateral',
                        d=config.DENOISE_STRENGTH,
                        sigma_color=config.BILATERAL_SIGMA_COLOR,
                        sigma_space=config.BILATERAL_SIGMA_SPACE)
    
    # Step 3: Enhance contrast
    image = apply_clahe(image)
    
    # Step 4: Normalize
    image = normalize_image(image)
    
    return image


if __name__ == "__main__":
    from config import Config
    
    print("Testing preprocessing utilities...")
    
    # Create dummy image
    test_img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Test preprocessing
    processed = preprocess_pipeline(test_img, Config)
    
    print(f"\nOriginal shape: {test_img.shape}")
    print(f"Processed shape: {processed.shape}")
    print(f"Processed range: [{processed.min():.3f}, {processed.max():.3f}]")
    
    print("\n✓ Preprocessing test successful!")