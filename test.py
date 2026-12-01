import torch
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
import json
from sklearn.metrics import classification_report

from config import Config
from models.attention_cnn import LightweightCrackDetector
from train import CrackDataset  # Reuse the dataset class from the training script
from utils.visualization import plot_confusion_matrix, plot_roc_curve, visualize_predictions

class Tester:
    """
    Evaluates the trained model on the test set.
    """

    def __init__(self, config, run_dir):
        self.config = config
        self.device = config.DEVICE
        self.run_dir = Path(run_dir)
        
        # Ensure the run directory and model exist
        if not self.run_dir.exists():
            raise FileNotFoundError(f"Run directory not found: {self.run_dir}")
        self.model_path = self.run_dir / 'best_model.pth'
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        print("\n" + "="*60)
        print("INITIALIZING MODEL FOR TESTING")
        print("="*60)
        
        # Load model
        self.model = LightweightCrackDetector(config).to(self.device)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        print(f"✓ Model loaded from: {self.model_path}")

        # Load test dataset
        print("\n" + "="*60)
        print("LOADING TEST DATASET")
        print("="*60)
        self.test_dataset = CrackDataset(config.DATA_SPLITS, 'test', config)
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY
        )

    def evaluate(self):
        """
        Runs the full evaluation pipeline.
        """
        print("\n" + "="*60)
        print("STARTING EVALUATION ON TEST SET")
        print("="*60)

        all_labels = []
        all_preds = []
        all_probs = []

        pbar = tqdm(self.test_loader, desc='Evaluating Test Set')
        
        with torch.no_grad():
            for batch in pbar:
                images = batch['image'].to(self.device)
                attention_maps = batch['attention_map'].to(self.device)
                direction_stacks = batch['direction_stack'].to(self.device)
                labels = batch['label'].to(self.device)

                outputs = self.model(images, attention_maps, direction_stacks)
                
                # Get probabilities and predictions
                probs = torch.softmax(outputs, dim=1)[:, 1] # Probability of 'crack' class
                _, preds = torch.max(outputs, 1)

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        # Generate and print classification report
        print("\n📊 CLASSIFICATION REPORT:")
        report = classification_report(all_labels, all_preds, target_names=['No Crack', 'Crack'], digits=4)
        print(report)
        
        # Save report to a file
        report_dict = classification_report(all_labels, all_preds, target_names=['No Crack', 'Crack'], output_dict=True)
        with open(self.run_dir / 'test_report.json', 'w') as f:
            json.dump(report_dict, f, indent=4)
        print(f"✓ Test report saved to {self.run_dir / 'test_report.json'}")


        # Generate visualizations
        print("\n🎨 GENERATING VISUALIZATIONS...")
        plot_confusion_matrix(all_labels, all_preds, save_path=self.run_dir / 'confusion_matrix.png')
        plot_roc_curve(all_labels, all_probs, save_path=self.run_dir / 'roc_curve.png')
        
        # Visualize some predictions
        # We need original images for this, let's grab a few
        num_viz_samples = 16
        sample_indices = np.random.choice(len(self.test_dataset), num_viz_samples, replace=False)
        
        viz_images = []
        for i in sample_indices:
            # We need to reload the image without augmentations for clean visualization
            img_path = self.test_dataset.images[i]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.config.IMG_SIZE, self.config.IMG_SIZE))
            viz_images.append(img)
            
        viz_true_labels = [all_labels[i] for i in sample_indices]
        viz_pred_labels = [all_preds[i] for i in sample_indices]
        viz_pred_probs = [all_probs[i] for i in sample_indices]
        
        visualize_predictions(
            images=viz_images,
            true_labels=viz_true_labels,
            pred_labels=viz_pred_labels,
            pred_probs=viz_pred_probs,
            save_path=self.run_dir / 'test_predictions.png',
            n_samples=num_viz_samples
        )
        
        print("\n" + "="*60)
        print("✓ EVALUATION COMPLETE!")
        print(f"  Results and plots saved in: {self.run_dir}")
        print("="*60)


if __name__ == '__main__':
    # --- IMPORTANT ---
    # You need to specify which training run you want to test.
    # Find the folder in your 'results/' directory.
    # Example: 'results/run_20251007_143000'
    
    # --- !! MODIFY THIS LINE !! ---
    # To make this easy, let's find the LATEST run folder automatically
    results_path = Path(Config.RESULTS_DIR)
    all_runs = sorted([d for d in results_path.iterdir() if d.is_dir()])
    if not all_runs:
        print("❌ No training runs found in 'results/'. Please run train.py first.")
    else:
        latest_run_dir = all_runs[-1]
        print(f"▶️ Automatically selecting the latest run for testing: {latest_run_dir.name}")
        
        # Initialize and run the tester
        tester = Tester(Config, run_dir=latest_run_dir)
        tester.evaluate()