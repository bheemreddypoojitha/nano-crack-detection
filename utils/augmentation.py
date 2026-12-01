"""
Advanced data augmentation for crack detection
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

def get_train_augmentation(config):
    """
    Training augmentation pipeline with crack-specific transforms
    """
    
    return A.Compose([
        # Geometric transforms
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=45,
            border_mode=cv2.BORDER_REFLECT,
            p=0.7
        ),
        
        # Optical distortions (important for crack detection)
        A.OpticalDistortion(
            distort_limit=0.3,
            shift_limit=0.3,
            border_mode=cv2.BORDER_REFLECT,
            p=0.3
        ),
        A.GridDistortion(
            num_steps=5,
            distort_limit=0.3,
            border_mode=cv2.BORDER_REFLECT,
            p=0.3
        ),
        
        # Brightness and contrast (industrial lighting conditions)
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.7
        ),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        
        # Noise addition (industrial environment)
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
            A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=1.0),
        ], p=0.5),
        
        # Blur (camera focus issues)
        A.OneOf([
            A.MotionBlur(blur_limit=7, p=1.0),
            A.GaussianBlur(blur_limit=7, p=1.0),
            A.MedianBlur(blur_limit=7, p=1.0),
        ], p=0.3),
        
        # Weather and lighting conditions
        A.RandomShadow(
            shadow_roi=(0, 0, 1, 1),
            num_shadows_lower=1,
            num_shadows_upper=2,
            shadow_dimension=5,
            p=0.2
        ),
        A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.1),
        
        # Color adjustments
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=10,
            p=0.3
        ),
        A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.3),
        
        # CLAHE for contrast enhancement
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
        
        # Coarse dropout (simulate occlusions)
        A.CoarseDropout(
            max_holes=8,
            max_height=32,
            max_width=32,
            min_holes=1,
            min_height=8,
            min_width=8,
            fill_value=0,
            p=0.3
        ),
        
        # Normalize
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_val_augmentation(config):
    """
    Validation augmentation (minimal)
    """
    
    return A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_test_augmentation(config):
    """
    Test augmentation (same as validation)
    """
    
    return A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_tta_augmentation(config):
    """
    Test-Time Augmentation
    """
    
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


class CrackAugmentor:
    """
    Custom augmentor specifically designed for crack detection
    """
    
    def __init__(self, config):
        self.config = config
        self.train_transform = get_train_augmentation(config)
        self.val_transform = get_val_augmentation(config)
        self.test_transform = get_test_augmentation(config)
        self.tta_transform = get_tta_augmentation(config)
    
    def apply_train(self, image):
        """Apply training augmentation"""
        augmented = self.train_transform(image=image)
        return augmented['image']
    
    def apply_val(self, image):
        """Apply validation augmentation"""
        augmented = self.val_transform(image=image)
        return augmented['image']
    
    def apply_test(self, image):
        """Apply test augmentation"""
        augmented = self.test_transform(image=image)
        return augmented['image']
    
    def apply_tta(self, image, n_aug=5):
        """
        Apply test-time augmentation
        Returns list of augmented images
        """
        augmented_images = []
        
        for _ in range(n_aug):
            aug = self.tta_transform(image=image)
            augmented_images.append(aug['image'])
        
        return augmented_images


def visualize_augmentation(image, augmentor, n_samples=9):
    """
    Visualize augmentation effects
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.ravel()
    
    # Original
    axes[0].imshow(image)
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    # Augmented versions
    for i in range(1, n_samples):
        aug_img = augmentor.apply_train(image)
        
        # Denormalize for visualization
        aug_img = aug_img.permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        aug_img = std * aug_img + mean
        aug_img = np.clip(aug_img, 0, 1)
        
        axes[i].imshow(aug_img)
        axes[i].set_title(f'Augmented {i}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('augmentation_samples.png', dpi=150, bbox_inches='tight')
    print("✓ Augmentation visualization saved to 'augmentation_samples.png'")


if __name__ == "__main__":
    from config import Config
    import cv2
    
    print("Testing augmentation pipeline...")
    
    # Create dummy image
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    # Create augmentor
    augmentor = CrackAugmentor(Config)
    
    # Test train augmentation
    aug_train = augmentor.apply_train(test_img)
    print(f"\nTrain augmentation:")
    print(f"  Input shape: {test_img.shape}")
    print(f"  Output shape: {aug_train.shape}")
    print(f"  Output type: {aug_train.dtype}")
    
    # Test TTA
    tta_images = augmentor.apply_tta(test_img, n_aug=5)
    print(f"\nTTA augmentation:")
    print(f"  Number of augmented images: {len(tta_images)}")
    
    print("\n✓ Augmentation test successful!")