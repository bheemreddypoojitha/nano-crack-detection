"""
Complete training pipeline for Multi-Stage Residual Fusion Crack Detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from config import Config
from models.residual_fusion import ResidualFusionPipeline
from models.attention_cnn import LightweightCrackDetector, FocalLoss
from utils.augmentation import CrackAugmentor
from utils.visualization import plot_training_history, plot_confusion_matrix


class CrackDataset(Dataset):
    """Custom dataset for crack detection with residual fusion"""
    
    def __init__(self, data_dir, split='train', config=None, augmentor=None):
        self.data_dir = Path(data_dir) / split
        self.config = config
        self.augmentor = augmentor
        self.split = split
        
        # Get all images
        self.crack_images = list((self.data_dir / 'crack').glob('*'))
        self.no_crack_images = list((self.data_dir / 'no_crack').glob('*'))
        
        # Filter valid images
        valid_ext = ['.jpg', '.png', '.jpeg', '.bmp']
        self.crack_images = [img for img in self.crack_images if img.suffix.lower() in valid_ext]
        self.no_crack_images = [img for img in self.no_crack_images if img.suffix.lower() in valid_ext]
        
        # Create labels
        self.images = self.crack_images + self.no_crack_images
        self.labels = [1] * len(self.crack_images) + [0] * len(self.no_crack_images)
        
        # Initialize residual fusion pipeline
        self.residual_pipeline = ResidualFusionPipeline(config)
        
        print(f"\n{split.upper()} Dataset:")
        print(f"  Crack images: {len(self.crack_images)}")
        print(f"  No-crack images: {len(self.no_crack_images)}")
        print(f"  Total: {len(self.images)}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.images[idx]
        label = self.labels[idx]
        
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.config.IMG_SIZE, self.config.IMG_SIZE))
        
        # Extract residual features
        features = self.residual_pipeline.process(image)
        
        # Apply augmentation
        if self.augmentor:
            if self.split == 'train':
                image_tensor = self.augmentor.apply_train(image)
            elif self.split == 'val':
                image_tensor = self.augmentor.apply_val(image)
            else:
                image_tensor = self.augmentor.apply_test(image)
        else:
            # Simple normalization
            image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        
        # Convert residual features to tensors
        attention_map = torch.from_numpy(features['attention_map']).unsqueeze(0).float()
        direction_stack = torch.from_numpy(features['direction_stack'].transpose(2, 0, 1)).float()
        
        return {
            'image': image_tensor,
            'attention_map': attention_map,
            'direction_stack': direction_stack,
            'label': torch.tensor(label, dtype=torch.long)
        }


class Trainer:
    """Complete training pipeline"""
    
    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE
        
        # Create directories
        config.create_directories()
        self.run_dir = config.RESULTS_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        print("\n" + "="*60)
        print("INITIALIZING MODEL")
        print("="*60)
        self.model = LightweightCrackDetector(config).to(self.device)
        print(f"✓ Model loaded: {config.BACKBONE}")
        print(f"  Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        # Initialize augmentor
        self.augmentor = CrackAugmentor(config)
        
        # Create datasets
        print("\n" + "="*60)
        print("LOADING DATASETS")
        print("="*60)
        self.train_dataset = CrackDataset(config.DATA_SPLITS, 'train', config, self.augmentor)
        self.val_dataset = CrackDataset(config.DATA_SPLITS, 'val', config, self.augmentor)
        
        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY
        )
        
        # Loss function
        if config.LOSS_FUNCTION == 'focal':
            self.criterion = FocalLoss(alpha=config.FOCAL_ALPHA, gamma=config.FOCAL_GAMMA)
        elif config.LOSS_FUNCTION == 'bce':
            self.criterion = nn.CrossEntropyLoss()
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        if config.OPTIMIZER == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), 
                                       lr=config.LEARNING_RATE,
                                       weight_decay=config.WEIGHT_DECAY)
        elif config.OPTIMIZER == 'adamw':
            self.optimizer = optim.AdamW(self.model.parameters(),
                                        lr=config.LEARNING_RATE,
                                        weight_decay=config.WEIGHT_DECAY)
        else:
            self.optimizer = optim.SGD(self.model.parameters(),
                                      lr=config.LEARNING_RATE,
                                      momentum=0.9,
                                      weight_decay=config.WEIGHT_DECAY)
        
        # Scheduler
        if config.SCHEDULER == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=config.EPOCHS
            )
        elif config.SCHEDULER == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=30, gamma=0.1
            )
        else:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', patience=10
            )
        
        # TensorBoard
        if config.USE_TENSORBOARD:
            self.writer = SummaryWriter(self.run_dir / 'tensorboard')
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'train_precision': [],
            'val_precision': [],
            'train_recall': [],
            'val_recall': [],
            'train_f1': [],
            'val_f1': []
        }
        
        self.best_val_f1 = 0.0
        
        print("\n✓ Trainer initialized successfully")
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS} [TRAIN]')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            attention_maps = batch['attention_map'].to(self.device)
            direction_stacks = batch['direction_stack'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images, attention_maps, direction_stacks)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Calculate metrics
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds) * 100
        epoch_precision = precision_score(all_labels, all_preds, average='binary', zero_division=0) * 100
        epoch_recall = recall_score(all_labels, all_preds, average='binary', zero_division=0) * 100
        epoch_f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0) * 100
        
        return epoch_loss, epoch_acc, epoch_precision, epoch_recall, epoch_f1
    
    def validate_epoch(self, epoch):
        """Validate for one epoch"""
        
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS} [VAL]  ')
        
        with torch.no_grad():
            for batch in pbar:
                images = batch['image'].to(self.device)
                attention_maps = batch['attention_map'].to(self.device)
                direction_stacks = batch['direction_stack'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                outputs = self.model(images, attention_maps, direction_stacks)
                loss = self.criterion(outputs, labels)
                
                # Statistics
                running_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Calculate metrics
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds) * 100
        epoch_precision = precision_score(all_labels, all_preds, average='binary', zero_division=0) * 100
        epoch_recall = recall_score(all_labels, all_preds, average='binary', zero_division=0) * 100
        epoch_f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0) * 100
        
        return epoch_loss, epoch_acc, epoch_precision, epoch_recall, epoch_f1, all_labels, all_preds
    
    def train(self):
        """Complete training loop"""
        
        print("\n" + "="*60)
        print("STARTING TRAINING")
        print("="*60)
        
        for epoch in range(self.config.EPOCHS):
            # Train
            train_loss, train_acc, train_prec, train_rec, train_f1 = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc, val_prec, val_rec, val_f1, val_labels, val_preds = self.validate_epoch(epoch)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['train_precision'].append(train_prec)
            self.history['val_precision'].append(val_prec)
            self.history['train_recall'].append(train_rec)
            self.history['val_recall'].append(val_rec)
            self.history['train_f1'].append(train_f1)
            self.history['val_f1'].append(val_f1)
            
            # Log to TensorBoard
            if self.config.USE_TENSORBOARD:
                self.writer.add_scalar('Loss/Train', train_loss, epoch)
                self.writer.add_scalar('Loss/Val', val_loss, epoch)
                self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
                self.writer.add_scalar('Accuracy/Val', val_acc, epoch)
                self.writer.add_scalar('F1-Score/Train', train_f1, epoch)
                self.writer.add_scalar('F1-Score/Val', val_f1, epoch)
                self.writer.add_scalar('LearningRate', self.optimizer.param_groups[0]['lr'], epoch)

            # Scheduler step
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{self.config.EPOCHS} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"  Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
            print(f"  Train F1: {train_f1:.2f}% | Val F1: {val_f1:.2f}%")

            # Save best model based on validation F1-score
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                torch.save(self.model.state_dict(), self.run_dir / 'best_model.pth')
                print(f"  ✨ New best model saved with F1-Score: {val_f1:.2f}%")

        # After training loop
        print("\n" + "="*60)
        print("TRAINING FINISHED")
        print("="*60)
        if self.config.USE_TENSORBOARD:
            self.writer.close()

        # Save history and final plots
        with open(self.run_dir / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=4)
        
        plot_training_history(self.history, save_path=self.run_dir / 'training_history.png')
        plot_confusion_matrix(val_labels, val_preds, save_path=self.run_dir / 'final_val_confusion_matrix.png')

        print(f"\n✓ Training artifacts saved to: {self.run_dir}")

if __name__ == '__main__':
    # Initialize and run the trainer
    trainer = Trainer(Config)
    trainer.train()