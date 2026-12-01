"""
Attention-Guided Lightweight CNN for Crack Detection
Innovation: Residual-guided attention mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class ResidualGuidedAttention(nn.Module):
    """
    Attention module guided by residual fusion features
    Innovation: Uses extracted residual signatures as attention weights
    """
    
    def __init__(self, channels, reduction=16):
        super().__init__()
        
        # Channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )
        
        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        # Residual guidance branch
        self.residual_guide = nn.Sequential(
            nn.Conv2d(1, channels, 1),  # Project residual map to feature channels
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x, residual_map=None):
        """
        Args:
            x: Feature maps [B, C, H, W]
            residual_map: Residual attention map [B, 1, H, W]
        """
        
        # Apply standard channel and spatial attention first
        x_att = x * self.channel_attention(x)
        
        avg_out = torch.mean(x_att, dim=1, keepdim=True)
        max_out, _ = torch.max(x_att, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        x_att = x_att * self.spatial_attention(spatial_input)
        
        # Now, apply the residual-guided attention (KEY INNOVATION)
        if residual_map is not None:
            # Resize residual map to match feature map size
            if residual_map.shape[-2:] != x_att.shape[-2:]:
                residual_map = F.interpolate(residual_map, size=x_att.shape[-2:], 
                                            mode='bilinear', align_corners=False)
            
            residual_att = self.residual_guide(residual_map)
            x_att = x_att * residual_att
        
        return x_att


class DirectionalAttention(nn.Module):
    """
    Attention module for directional crack features
    Innovation: Direction-aware feature enhancement
    """
    
    def __init__(self, in_channels):
        super().__init__()
        
        # Process 4 directional features
        self.direction_conv = nn.Sequential(
            nn.Conv2d(4, in_channels, 1),  # 4 directions -> feature channels
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x, direction_stack=None):
        """
        Args:
            x: Feature maps [B, C, H, W]
            direction_stack: Directional features [B, 4, H, W]
        """
        if direction_stack is not None:
            # Resize to match feature size
            if direction_stack.shape[-2:] != x.shape[-2:]:
                direction_stack = F.interpolate(direction_stack, size=x.shape[-2:],
                                               mode='bilinear', align_corners=False)
            
            dir_att = self.direction_conv(direction_stack)
            x = x * dir_att
        
        return x


class LightweightCrackDetector(nn.Module):
    """
    Complete Lightweight CNN with Multi-Stage Residual Fusion
    Innovation: Combines efficient backbone with residual-guided attention
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # Lightweight backbone (EfficientNet)
        self.backbone = timm.create_model(
            config.BACKBONE,
            pretrained=True,
            features_only=True,
            out_indices=(1, 2, 3, 4)  # Multi-scale features
        )
        
        # Get feature dimensions
        with torch.no_grad():
            dummy = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE)
            features = self.backbone(dummy)
            self.feature_dims = [f.shape[1] for f in features]
        
        # Attention modules for each scale
        self.residual_attentions = nn.ModuleList([
            ResidualGuidedAttention(dim, config.ATTENTION_REDUCTION)
            for dim in self.feature_dims
        ])
        
        self.directional_attentions = nn.ModuleList([
            DirectionalAttention(dim)
            for dim in self.feature_dims
        ])
        
        # Feature fusion
        total_channels = sum(self.feature_dims)
        self.fusion = nn.Sequential(
            nn.Conv2d(total_channels, 512, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(config.DROPOUT)
        )
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, config.NUM_CLASSES)
        )
    
    def forward(self, x, residual_map=None, direction_stack=None):
        """
        Args:
            x: Input image [B, 3, H, W]
            residual_map: Residual attention map [B, 1, H, W]
            direction_stack: Directional features [B, 4, H, W]
        """
        
        # Extract multi-scale features from backbone
        features = self.backbone(x)
        
        # Apply attention at each scale
        attended_features = []
        for i, feat in enumerate(features):
            # Residual-guided attention
            feat = self.residual_attentions[i](feat, residual_map)
            
            # Directional attention
            feat = self.directional_attentions[i](feat, direction_stack)
            
            attended_features.append(feat)
        
        # Resize all features to same size (largest scale, e.g., features[-1])
        target_size = attended_features[-1].shape[-2:]
        resized_features = []
        for feat in attended_features:
            resized_features.append(
                F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            )
        
        # Concatenate multi-scale features
        fused = torch.cat(resized_features, dim=1)
        
        # Feature fusion
        fused = self.fusion(fused)
        
        # Classification
        output = self.classifier(fused)
        
        return output


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    """
    
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


if __name__ == "__main__":
    from config import Config
    
    print("Testing Lightweight Crack Detector...")
    
    # Create model
    model = LightweightCrackDetector(Config)
    
    # Test input
    batch_size = 2
    x = torch.randn(batch_size, 3, Config.IMG_SIZE, Config.IMG_SIZE)
    residual_map = torch.randn(batch_size, 1, Config.IMG_SIZE, Config.IMG_SIZE)
    direction_stack = torch.randn(batch_size, 4, Config.IMG_SIZE, Config.IMG_SIZE)
    
    # Forward pass
    output = model(x, residual_map, direction_stack)
    
    print(f"\nModel architecture test:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    print("\n✓ Model test successful!")