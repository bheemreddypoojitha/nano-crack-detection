import torch
import cv2
import numpy as np
from pathlib import Path
import argparse
import time

from config import Config
from models.residual_fusion import ResidualFusionPipeline
from models.attention_cnn import LightweightCrackDetector
from utils.augmentation import get_test_augmentation
from utils.visualization import visualize_residual_fusion, create_overlay

class Predictor:
    """
    Performs inference on a single image using the trained model.
    """

    def __init__(self, model_path):
        self.config = Config
        self.device = self.config.DEVICE
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        # Load model
        self.model = LightweightCrackDetector(self.config).to(self.device)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        print(f"✓ Model loaded from: {self.model_path}")
        
        # Initialize preprocessing pipeline
        self.residual_pipeline = ResidualFusionPipeline(self.config)
        
        # Get transforms (without ToTensorV2 initially for visualization)
        self.transform = get_test_augmentation(self.config)

    def predict(self, image_path: str, visualize: bool = True):
        """
        Predicts whether an image contains a crack and visualizes the process.
        """
        print("\n" + "="*60)
        print(f"🔎 PROCESSING IMAGE: {Path(image_path).name}")
        print("="*60)

        # 1. Load Image
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Error: Could not read image at {image_path}")
            return
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_image = image.copy()
        image = cv2.resize(image, (self.config.IMG_SIZE, self.config.IMG_SIZE))

        # 2. Extract Residual & Directional Features (Your Core Innovation!)
        start_time = time.time()
        features = self.residual_pipeline.process(image)
        feature_gen_time = time.time() - start_time
        print(f"  - Feature extraction time: {feature_gen_time:.4f}s")
        
        # 3. Prepare Tensors for Model
        image_tensor = self.transform(image=image)['image'].unsqueeze(0).to(self.device)
        attention_map = torch.from_numpy(features['attention_map']).unsqueeze(0).unsqueeze(0).float().to(self.device)
        direction_stack = torch.from_numpy(features['direction_stack'].transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)

        # 4. Perform Inference
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model(image_tensor, attention_map, direction_stack)
        
        probs = torch.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(probs, 1)
        
        prediction = "Crack" if pred_idx.item() == 1 else "No Crack"
        confidence_score = confidence.item()
        inference_time = time.time() - start_time
        print(f"  - Model inference time: {inference_time:.4f}s")
        
        # 5. Display Results
        print("\n✨ --- PREDICTION RESULT --- ✨")
        result_color = "\033[91m" if prediction == "Crack" else "\033[92m"
        print(f"  Prediction: {result_color}{prediction.upper()}\033[0m")
        print(f"  Confidence: {confidence_score:.2%}")
        print("-----------------------------\n")

        # 6. Visualization
        if visualize:
            print("🎨 Generating visualizations...")
            run_name = self.model_path.parent.name
            output_dir = Path(self.config.RESULTS_DIR) / run_name / 'inference_outputs'
            output_dir.mkdir(exist_ok=True)
            
            # Detailed feature visualization
            viz_save_path = output_dir / f"{Path(image_path).stem}_feature_pipeline.png"
            visualize_residual_fusion(image, features, save_path=viz_save_path)
            
            # Simple overlay for final result
            final_overlay = create_overlay(original_image, cv2.resize(features['attention_map'], (original_image.shape[1], original_image.shape[0])), alpha=0.5)
            # Add text
            text = f"Pred: {prediction} ({confidence_score:.1%})"
            cv2.putText(final_overlay, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)
            
            overlay_save_path = output_dir / f"{Path(image_path).stem}_prediction_overlay.png"
            cv2.imwrite(str(overlay_save_path), cv2.cvtColor(final_overlay, cv2.COLOR_RGB2BGR))
            print(f"✓ Inference results saved in: {output_dir}")
            

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Crack Detection Inference Script")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image.")
    parser.add_argument("--run_dir", type=str, default=None, help="Path to specific run directory (e.g., 'results/run_...')")
    args = parser.parse_args()

    # Find model path
    if args.run_dir:
        model_path = Path(args.run_dir) / 'best_model.pth'
    else:
        # Find the latest run automatically
        results_path = Path(Config.RESULTS_DIR)
        all_runs = sorted([d for d in results_path.iterdir() if d.is_dir()])
        if not all_runs:
            print("❌ No training runs found. Please run train.py first.")
            exit()
        latest_run_dir = all_runs[-1]
        model_path = latest_run_dir / 'best_model.pth'
        print(f"▶️ Automatically using model from latest run: {latest_run_dir.name}")
        
    # Initialize predictor and run inference
    predictor = Predictor(model_path=model_path)
    predictor.predict(image_path=args.image, visualize=True)