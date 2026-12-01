"""
Configuration file for Multi-Stage Residual Fusion Crack Detection
"""

import torch
from pathlib import Path

class Config:
    # Paths
    DATA_RAW = Path('data/raw')
    DATA_PROCESSED = Path('data/processed')
    DATA_SPLITS = Path('data/splits')
    MODELS_DIR = Path('saved_models')
    RESULTS_DIR = Path('results')
    
    # Dataset
    IMG_SIZE = 256
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    # Multi-Stage Residual Fusion Parameters
    SCALES = [1, 2, 4, 8]  # Multi-scale pyramid levels
    GAUSSIAN_KERNELS = [(3, 3), (5, 5), (7, 7), (9, 9)]  # For each scale
    SIGMA_VALUES = [0.5, 1.0, 1.5, 2.0]  # Gaussian blur sigmas
    
    # Directional Residual Mapping (8 directions)
    SOBEL_DIRECTIONS = ['horizontal', 'vertical', 'diagonal_45', 'diagonal_135',
                        'all']  # Edge detection directions
    
    # Edge Detection
    CANNY_LOW_THRESHOLD = 50
    CANNY_HIGH_THRESHOLD = 150
    SOBEL_KSIZE = 3
    
    # Attention Mechanism
    ATTENTION_TYPE = 'residual_guided'  # residual_guided, spatial, channel
    ATTENTION_REDUCTION = 16
    
    # Model Architecture
    BACKBONE = 'efficientnet_b0'  # Lightweight backbone
    NUM_CLASSES = 2  # Crack / No-Crack
    DROPOUT = 0.3
    
    # Training
    BATCH_SIZE = 8
    EPOCHS = 100
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    
    # Optimizer
    OPTIMIZER = 'adamw'  # adam, adamw, sgd
    SCHEDULER = 'cosine'  # cosine, step, plateau
    
    # Loss Function
    LOSS_FUNCTION = 'focal'  # focal, bce, weighted_bce
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0
    
    # Data Augmentation
    USE_AUGMENTATION = True
    AUGMENTATION_PROB = 0.8
    
    # Hardware
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # Logging
    LOG_INTERVAL = 10
    SAVE_INTERVAL = 5
    USE_TENSORBOARD = True
    
    # Inference
    CONFIDENCE_THRESHOLD = 0.5
    VISUALIZATION_ALPHA = 0.4  # Overlay transparency
    
    # Noise Handling (for industrial conditions)
    DENOISE_STRENGTH = 5
    BILATERAL_SIGMA_COLOR = 75
    BILATERAL_SIGMA_SPACE = 75
    
    # Post-processing
    MORPHOLOGY_KERNEL = (3, 3)
    MIN_CRACK_AREA = 50  # pixels
    
    @classmethod
    def create_directories(cls):
        """Create all necessary directories"""
        for attr_name in dir(cls):
            attr = getattr(cls, attr_name)
            if isinstance(attr, Path) and attr_name.isupper():
                attr.mkdir(parents=True, exist_ok=True)
        
        print("✓ All directories created")
    
    @classmethod
    def print_config(cls):
        """Print configuration summary"""
        print("\n" + "="*60)
        print("CONFIGURATION SUMMARY")
        print("="*60)
        print(f"Image Size: {cls.IMG_SIZE}x{cls.IMG_SIZE}")
        print(f"Batch Size: {cls.BATCH_SIZE}")
        print(f"Epochs: {cls.EPOCHS}")
        print(f"Learning Rate: {cls.LEARNING_RATE}")
        print(f"Device: {cls.DEVICE}")
        print(f"Backbone: {cls.BACKBONE}")
        print(f"Multi-Scale Levels: {len(cls.SCALES)}")
        print(f"Augmentation: {cls.USE_AUGMENTATION}")
        print("="*60 + "\n")

if __name__ == "__main__":
    Config.create_directories()
    Config.print_config()