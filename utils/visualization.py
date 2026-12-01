"""
Visualization utilities for crack detection
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

def visualize_residual_fusion(original, features_dict, save_path=None):
    """
    Visualize multi-stage residual fusion results
    """
    
    fig = plt.figure(figsize=(20, 12))
    
    # Original image
    plt.subplot(3, 4, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title('Original Image', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    # Denoised
    if 'denoised' in features_dict:
        plt.subplot(3, 4, 2)
        plt.imshow(cv2.cvtColor(features_dict['denoised'], cv2.COLOR_BGR2RGB))
        plt.title('Denoised (Industrial)', fontsize=14, fontweight='bold')
        plt.axis('off')
    
    # Fused residual
    if 'fused_residual' in features_dict:
        plt.subplot(3, 4, 3)
        plt.imshow(features_dict['fused_residual'], cmap='hot')
        plt.title('Multi-Scale Fused Residual', fontsize=14, fontweight='bold')
        plt.colorbar(fraction=0.046)
        plt.axis('off')
    
    # Enhanced residual
    if 'enhanced_residual' in features_dict:
        plt.subplot(3, 4, 4)
        plt.imshow(features_dict['enhanced_residual'], cmap='jet')
        plt.title('Enhanced Residual', fontsize=14, fontweight='bold')
        plt.colorbar(fraction=0.046)
        plt.axis('off')
    
    # Edges
    if 'edges' in features_dict:
        plt.subplot(3, 4, 5)
        plt.imshow(features_dict['edges'], cmap='gray')
        plt.title('Canny Edges', fontsize=14, fontweight='bold')
        plt.axis('off')
    
    # Magnitude
    if 'magnitude' in features_dict:
        plt.subplot(3, 4, 6)
        plt.imshow(features_dict['magnitude'], cmap='viridis')
        plt.title('Directional Magnitude', fontsize=14, fontweight='bold')
        plt.colorbar(fraction=0.046)
        plt.axis('off')
    
    # Direction map
    if 'direction_map' in features_dict:
        plt.subplot(3, 4, 7)
        direction_vis = features_dict['direction_map']
        plt.imshow(direction_vis, cmap='hsv')
        plt.title('Direction Map', fontsize=14, fontweight='bold')
        plt.colorbar(fraction=0.046, ticks=[0, 1, 2, 3], 
                    label='0:H, 1:V, 2:D45, 3:D135')
        plt.axis('off')
    
    # Attention map
    if 'attention_map' in features_dict:
        plt.subplot(3, 4, 8)
        plt.imshow(features_dict['attention_map'], cmap='plasma')
        plt.title('Attention Map', fontsize=14, fontweight='bold')
        plt.colorbar(fraction=0.046)
        plt.axis('off')
    
    # Overlay original with attention
    plt.subplot(3, 4, 9)
    if 'attention_map' in features_dict:
        overlay = create_overlay(original, features_dict['attention_map'], alpha=0.4)
        plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        plt.title('Attention Overlay', fontsize=14, fontweight='bold')
        plt.axis('off')
    
    # Overlay original with residual
    plt.subplot(3, 4, 10)
    if 'enhanced_residual' in features_dict:
        overlay = create_overlay(original, features_dict['enhanced_residual'], alpha=0.5, colormap=cv2.COLORMAP_JET)
        plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        plt.title('Residual Overlay', fontsize=14, fontweight='bold')
        plt.axis('off')
    
    # Directional visualization
    plt.subplot(3, 4, 11)
    if 'direction_map' in features_dict and 'magnitude' in features_dict:
        from models.residual_fusion import DirectionalResidualMapper
        mapper = DirectionalResidualMapper()
        dir_vis = mapper.visualize_directions(features_dict['direction_map'], 
                                              features_dict['magnitude'])
        plt.imshow(cv2.cvtColor(dir_vis, cv2.COLOR_BGR2RGB))
        plt.title('Directional Crack Map', fontsize=14, fontweight='bold')
        plt.axis('off')
    
    # Combined final result
    plt.subplot(3, 4, 12)
    if 'enhanced_residual' in features_dict and 'attention_map' in features_dict:
        combined = cv2.addWeighted(
            features_dict['enhanced_residual'], 0.5,
            (features_dict['attention_map'] * 255).astype(np.uint8), 0.5, 0
        )
        plt.imshow(combined, cmap='hot')
        plt.title('Final Feature Map', fontsize=14, fontweight='bold')
        plt.colorbar(fraction=0.046)
        plt.axis('off')
    
    plt.suptitle('Multi-Stage Residual Fusion + Directional Mapping Pipeline', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_overlay(image, mask, alpha=0.4, colormap=cv2.COLORMAP_PLASMA):
    """Create overlay of mask on image"""
    
    # Normalize mask
    if mask.dtype != np.uint8:
        mask = cv2.normalize(mask, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Apply colormap
    colored_mask = cv2.applyColorMap(mask, colormap)
    
    # Ensure image is BGR
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # Blend
    overlay = cv2.addWeighted(image, 1-alpha, colored_mask, alpha, 0)
    
    return overlay


def plot_training_history(history, save_path='training_history.png'):
    """Plot training and validation metrics"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Loss vs Epoch', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Acc', linewidth=2)
    axes[0, 1].plot(history['val_acc'], label='Val Acc', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0, 1].set_title('Accuracy vs Epoch', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Precision
    if 'train_precision' in history:
        axes[1, 0].plot(history['train_precision'], label='Train Precision', linewidth=2)
        axes[1, 0].plot(history['val_precision'], label='Val Precision', linewidth=2)
        axes[1, 0].set_xlabel('Epoch', fontsize=12)
        axes[1, 0].set_ylabel('Precision', fontsize=12)
        axes[1, 0].set_title('Precision vs Epoch', fontsize=14, fontweight='bold')
        axes[1, 0].legend(fontsize=10)
        axes[1, 0].grid(True, alpha=0.3)
    
    # Recall
    if 'train_recall' in history:
        axes[1, 1].plot(history['train_recall'], label='Train Recall', linewidth=2)
        axes[1, 1].plot(history['val_recall'], label='Val Recall', linewidth=2)
        axes[1, 1].set_xlabel('Epoch', fontsize=12)
        axes[1, 1].set_ylabel('Recall', fontsize=12)
        axes[1, 1].set_title('Recall vs Epoch', fontsize=14, fontweight='bold')
        axes[1, 1].legend(fontsize=10)
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Training History', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Training history saved to {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, classes=['No Crack', 'Crack'], 
                         save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Count'}, annot_kws={'size': 16})
    
    plt.xlabel('Predicted', fontsize=14, fontweight='bold')
    plt.ylabel('True', fontsize=14, fontweight='bold')
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    
    # Add percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j+0.5, i+0.7, f'({cm_percent[i,j]:.1f}%)', 
                    ha='center', va='center', fontsize=12, color='gray')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to {save_path}")
    plt.close()


def plot_roc_curve(y_true, y_scores, save_path='roc_curve.png'):
    """Plot ROC curve"""
    
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=3, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    plt.title('Receiver Operating Characteristic (ROC) Curve', 
              fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ ROC curve saved to {save_path}")
    plt.close()


def visualize_predictions(images, true_labels, pred_labels, pred_probs, 
                         class_names=['No Crack', 'Crack'],
                         save_path='predictions.png', n_samples=16):
    """Visualize model predictions"""
    
    n_samples = min(n_samples, len(images))
    n_cols = 4
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows*4))
    axes = axes.ravel() if n_samples > 1 else [axes]
    
    for idx in range(n_samples):
        img = images[idx]
        true_label = true_labels[idx]
        pred_label = pred_labels[idx]
        pred_prob = pred_probs[idx]
        
        # Denormalize if needed
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        
        # Convert to RGB if grayscale
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[0] == 3:  # CHW to HWC
            img = np.transpose(img, (1, 2, 0))
        
        axes[idx].imshow(img)
        
        # Color based on correctness
        color = 'green' if true_label == pred_label else 'red'
        
        title = f"True: {class_names[true_label]}\n"
        title += f"Pred: {class_names[pred_label]} ({pred_prob:.2%})"
        
        axes[idx].set_title(title, fontsize=10, fontweight='bold', color=color)
        axes[idx].axis('off')
    
    # Hide extra subplots
    for idx in range(n_samples, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Model Predictions (Green=Correct, Red=Wrong)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Predictions visualization saved to {save_path}")
    plt.close()


def visualize_attention_maps(image, attention_maps, save_path='attention_maps.png'):
    """Visualize attention maps at different layers"""
    
    n_maps = len(attention_maps)
    n_cols = 4
    n_rows = (n_maps + 1 + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows*4))
    axes = axes.ravel()
    
    # Original image
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Attention maps
    for idx, (layer_name, att_map) in enumerate(attention_maps.items(), 1):
        if isinstance(att_map, torch.Tensor):
            att_map = att_map.detach().cpu().numpy()
        
        # Average across channels if needed
        if len(att_map.shape) == 3:
            att_map = np.mean(att_map, axis=0)
        
        # Normalize
        att_map = cv2.normalize(att_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        # Resize to image size
        att_map = cv2.resize(att_map, (image.shape[1], image.shape[0]))
        
        # Create overlay
        overlay = create_overlay(image, att_map, alpha=0.5)
        
        axes[idx].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[idx].set_title(f'{layer_name}', fontsize=10, fontweight='bold')
        axes[idx].axis('off')
    
    # Hide extra subplots
    for idx in range(n_maps + 1, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Attention Maps Visualization', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Attention maps saved to {save_path}")
    plt.close()


def create_comparison_grid(images_dict, titles, save_path='comparison.png'):
    """Create comparison grid of multiple images"""
    
    n_images = len(images_dict)
    n_cols = min(4, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*4, n_rows*4))
    if n_images == 1:
        axes = [axes]
    else:
        axes = axes.ravel()
    
    for idx, (key, img) in enumerate(images_dict.items()):
        if len(img.shape) == 3 and img.shape[2] == 3:
            axes[idx].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        elif len(img.shape) == 2:
            axes[idx].imshow(img, cmap='gray')
        else:
            axes[idx].imshow(img)
        
        axes[idx].set_title(titles[idx], fontsize=12, fontweight='bold')
        axes[idx].axis('off')
    
    for idx in range(n_images, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Comparison saved to {save_path}")
    plt.close()


if __name__ == "__main__":
    print("Testing visualization utilities...")
    
    # Create dummy data
    img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    mask = np.random.rand(256, 256).astype(np.float32)
    
    # Test overlay
    overlay = create_overlay(img, mask)
    print(f"Overlay shape: {overlay.shape}")
    
    # Test confusion matrix
    y_true = np.random.randint(0, 2, 100)
    y_pred = np.random.randint(0, 2, 100)
    plot_confusion_matrix(y_true, y_pred, save_path='test_cm.png')
    
    print("\n✓ Visualization test successful!")