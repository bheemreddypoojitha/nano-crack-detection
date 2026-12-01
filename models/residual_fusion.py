"""
Multi-Stage Residual Fusion + Directional Residual Mapping
This is the CORE INNOVATION of the project
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

class MultiScaleResidualExtractor:
    """
    Extract residual features at multiple scales
    Key Innovation: Multi-stage pyramid decomposition
    """
    
    def __init__(self, scales=[1, 2, 4, 8], kernels=[(3,3), (5,5), (7,7), (9,9)],
                 sigmas=[0.5, 1.0, 1.5, 2.0]):
        self.scales = scales
        self.kernels = kernels
        self.sigmas = sigmas
    
    def extract_residual_at_scale(self, image: np.ndarray, scale: int, 
                                   kernel: Tuple[int, int], sigma: float) -> np.ndarray:
        """Extract residual at specific scale"""
        
        # Downsample
        if scale > 1:
            h, w = image.shape[:2]
            scaled_img = cv2.resize(image, (w//scale, h//scale), 
                                   interpolation=cv2.INTER_AREA)
        else:
            scaled_img = image.copy()
        
        # Apply Gaussian blur (low-pass filter)
        blurred = cv2.GaussianBlur(scaled_img, kernel, sigma)
        
        # Compute residual (high-pass filter)
        residual = cv2.subtract(scaled_img, blurred)
        
        # Upsample back to original size
        if scale > 1:
            residual = cv2.resize(residual, (image.shape[1], image.shape[0]),
                                 interpolation=cv2.INTER_CUBIC)
        
        return residual
    
    def fuse_residuals(self, residuals: List[np.ndarray]) -> np.ndarray:
        """
        Fuse multi-scale residuals using weighted combination
        Innovation: Adaptive weight based on residual energy
        """
        
        # Calculate weights based on residual energy
        weights = []
        for res in residuals:
            energy = np.sum(res ** 2)
            weights.append(energy)
        
        # Normalize weights
        weights = np.array(weights)
        weights = weights / (np.sum(weights) + 1e-8)
        
        # Weighted fusion
        fused = np.zeros_like(residuals[0], dtype=np.float32)
        for res, weight in zip(residuals, weights):
            fused += weight * res.astype(np.float32)
        
        return fused
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Extract and fuse multi-scale residuals"""
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Extract residuals at each scale
        residuals = []
        for scale, kernel, sigma in zip(self.scales, self.kernels, self.sigmas):
            res = self.extract_residual_at_scale(gray, scale, kernel, sigma)
            residuals.append(res)
        
        # Fuse all residuals
        fused_residual = self.fuse_residuals(residuals)
        
        return fused_residual


class DirectionalResidualMapper:
    """
    Encode stress-oriented crack directions
    Key Innovation: Direction-aware edge detection
    """
    
    def __init__(self):
        # Define directional kernels (Sobel-based)
        self.kernels = {
            'horizontal': np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
            'vertical': np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
            'diagonal_45': np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]),
            'diagonal_135': np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]]),
        }
    
    def compute_directional_response(self, image: np.ndarray, direction: str) -> np.ndarray:
        """Compute directional edge response"""
        kernel = self.kernels[direction]
        response = cv2.filter2D(image, -1, kernel)
        return np.abs(response)
    
    def encode_direction_map(self, image: np.ndarray) -> np.ndarray:
        """
        Create direction-encoded feature map
        Innovation: Multi-directional encoding for stress analysis
        """
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Compute responses in all directions
        responses = {}
        for direction in self.kernels.keys():
            responses[direction] = self.compute_directional_response(gray, direction)
        
        # Stack directional responses
        direction_stack = np.stack(list(responses.values()), axis=-1)
        
        # Compute dominant direction at each pixel
        dominant_direction = np.argmax(direction_stack, axis=-1)
        
        # Compute magnitude
        magnitude = np.max(direction_stack, axis=-1)
        
        return dominant_direction, magnitude, direction_stack
    
    def visualize_directions(self, dominant_direction: np.ndarray, 
                            magnitude: np.ndarray) -> np.ndarray:
        """Create colored visualization of crack directions"""
        
        # Color map for directions
        colors = {
            0: [255, 0, 0],      # Horizontal - Red
            1: [0, 255, 0],      # Vertical - Green
            2: [0, 0, 255],      # Diagonal 45 - Blue
            3: [255, 255, 0],    # Diagonal 135 - Yellow
        }
        
        h, w = dominant_direction.shape
        vis = np.zeros((h, w, 3), dtype=np.uint8)
        
        for direction_idx, color in colors.items():
            mask = dominant_direction == direction_idx
            vis[mask] = color
        
        # Weight by magnitude
        magnitude_norm = cv2.normalize(magnitude, None, 0, 1, cv2.NORM_MINMAX)
        vis = (vis * magnitude_norm[:, :, np.newaxis]).astype(np.uint8)
        
        return vis


class ResidualFusionPipeline:
    """
    Complete Multi-Stage Residual Fusion + Directional Mapping Pipeline
    """
    
    def __init__(self, config):
        self.config = config
        self.residual_extractor = MultiScaleResidualExtractor(
            scales=config.SCALES,
            kernels=config.GAUSSIAN_KERNELS,
            sigmas=config.SIGMA_VALUES
        )
        self.directional_mapper = DirectionalResidualMapper()
    
    def apply_edge_detection(self, image: np.ndarray) -> np.ndarray:
        """Apply Canny edge detection"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        edges = cv2.Canny(gray, 
                         self.config.CANNY_LOW_THRESHOLD,
                         self.config.CANNY_HIGH_THRESHOLD)
        return edges
    
    def denoise_industrial(self, image: np.ndarray) -> np.ndarray:
        """Denoise for industrial conditions"""
        denoised = cv2.bilateralFilter(
            image,
            self.config.DENOISE_STRENGTH,
            self.config.BILATERAL_SIGMA_COLOR,
            self.config.BILATERAL_SIGMA_SPACE
        )
        return denoised
    
    def process(self, image: np.ndarray) -> dict:
        """
        Complete processing pipeline
        Returns dictionary of all features for attention guidance
        """
        
        # Step 1: Denoise (industrial noise handling)
        if len(image.shape) == 3:
            denoised = self.denoise_industrial(image)
        else:
            denoised = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            denoised = self.denoise_industrial(denoised)
        
        # Step 2: Multi-scale residual extraction
        fused_residual = self.residual_extractor(denoised)
        
        # Step 3: Directional residual mapping
        direction_map, magnitude, direction_stack = \
            self.directional_mapper.encode_direction_map(denoised)
        
        # Step 4: Edge detection
        edges = self.apply_edge_detection(denoised)
        
        # Step 5: Combine residual with edges
        residual_norm = cv2.normalize(fused_residual, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        enhanced_residual = cv2.addWeighted(residual_norm, 0.7, edges, 0.3, 0)
        
        # Step 6: Create attention map
        attention_map = self.create_attention_map(fused_residual, magnitude)
        
        return {
            'denoised': denoised,
            'fused_residual': fused_residual,
            'direction_map': direction_map,
            'magnitude': magnitude,
            'direction_stack': direction_stack,
            'edges': edges,
            'enhanced_residual': enhanced_residual,
            'attention_map': attention_map
        }
    
    def create_attention_map(self, residual: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
        """Create attention map from residual and directional magnitude"""
        
        # Normalize both
        res_norm = cv2.normalize(residual, None, 0, 1, cv2.NORM_MINMAX)
        mag_norm = cv2.normalize(magnitude, None, 0, 1, cv2.NORM_MINMAX)
        
        # Combine (weighted)
        attention = 0.6 * res_norm + 0.4 * mag_norm
        
        # Apply threshold
        attention = np.where(attention > 0.3, attention, 0)
        
        return attention


def convert_to_tensor(features: dict, device: torch.device) -> dict:
    """Convert numpy features to PyTorch tensors"""
    
    tensor_dict = {}
    for key, value in features.items():
        if isinstance(value, np.ndarray):
            # Normalize to [0, 1]
            if value.dtype == np.uint8:
                value = value.astype(np.float32) / 255.0
            else:
                value = value.astype(np.float32)
            
            # Add channel dimension if needed
            if len(value.shape) == 2:
                value = value[np.newaxis, ...]  # Add channel dim
            elif len(value.shape) == 3:
                value = np.transpose(value, (2, 0, 1))  # HWC to CHW
            
            tensor_dict[key] = torch.from_numpy(value).unsqueeze(0).to(device)
    
    return tensor_dict


if __name__ == "__main__":
    # Test the pipeline
    from config import Config
    
    print("Testing Multi-Stage Residual Fusion Pipeline...")
    
    # Create dummy image
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    # Create pipeline
    pipeline = ResidualFusionPipeline(Config)
    
    # Process
    features = pipeline.process(test_img)
    
    print("\nExtracted features:")
    for key, value in features.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
    
    print("\n✓ Pipeline test successful!")