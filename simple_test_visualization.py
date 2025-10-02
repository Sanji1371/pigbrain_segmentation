import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import json
from tqdm import tqdm
from mask_rcnn import MaskRCNNWrapper
from data_processing import load_data, process_slices

def calculate_iou(pred_mask, target_mask):
    """Calculate Intersection over Union between prediction and target mask."""
    pred_mask = pred_mask.bool()
    target_mask = target_mask.bool()
    
    intersection = (pred_mask & target_mask).sum().float()
    union = (pred_mask | target_mask).sum().float()
    
    if union == 0:
        return 0.0
    
    return (intersection / union).item()

def calculate_dice(pred_mask, target_mask):
    """Calculate Dice coefficient between prediction and target mask."""
    pred_mask = pred_mask.float().flatten()
    target_mask = target_mask.float().flatten()
    
    smooth = 1e-5
    intersection = (pred_mask * target_mask).sum()
    
    return ((2. * intersection + smooth) / 
            (pred_mask.sum() + target_mask.sum() + smooth)).item()

def categorize_prediction(iou_score, dice_score):
    """Categorize prediction quality based on IoU and Dice scores."""
    avg_score = (iou_score + dice_score) / 2
    
    if avg_score >= 0.85:
        return "Best"
    elif avg_score >= 0.70:
        return "Good"
    else:
        return "Bad"

def create_distribution_plots(iou_scores, dice_scores, categories, output_dir):
    """Create distribution plots for IoU and Dice scores with category coloring."""
    # Convert to numpy arrays
    iou_array = np.array(iou_scores)
    dice_array = np.array(dice_scores)
    categories_array = np.array(categories)
    
    # Create category color mapping
    category_colors = {
        "Best": "green",
        "Good": "blue",
        "Bad": "red"
    }
    
    # 1. Combined histogram with distribution and line
    plt.figure(figsize=(12, 8))
    
    # Set up the color palette for categories
    palette = {cat: category_colors[cat] for cat in np.unique(categories_array)}
    
    # IoU Distribution by Category
    plt.subplot(2, 2, 1)
    for category in ["Bad", "Good", "Best"]:  # Order matters for legend
        mask = categories_array == category
        if np.any(mask):
            sns.histplot(iou_array[mask], kde=True, color=category_colors[category], 
                         label=f"{category} (n={np.sum(mask)})", alpha=0.6)
    
    plt.axvline(x=np.mean(iou_array), color='black', linestyle='--', linewidth=1.5, 
                label=f'Mean IoU: {np.mean(iou_array):.4f}')
    plt.title('IoU Score Distribution by Category')
    plt.xlabel('IoU Score')
    plt.ylabel('Count')
    plt.legend()
    
    # Dice Distribution by Category
    plt.subplot(2, 2, 2)
    for category in ["Bad", "Good", "Best"]:  # Order matters for legend
        mask = categories_array == category
        if np.any(mask):
            sns.histplot(dice_array[mask], kde=True, color=category_colors[category], 
                         label=f"{category} (n={np.sum(mask)})", alpha=0.6)
    
    plt.axvline(x=np.mean(dice_array), color='black', linestyle='--', linewidth=1.5, 
                label=f'Mean Dice: {np.mean(dice_array):.4f}')
    plt.title('Dice Score Distribution by Category')
    plt.xlabel('Dice Score')
    plt.ylabel('Count')
    plt.legend()
    
    # Bar chart for IoU by Category
    plt.subplot(2, 2, 3)
    category_mean_iou = {cat: np.mean(iou_array[categories_array == cat]) for cat in np.unique(categories_array)}
    categories_sorted = sorted(category_mean_iou.keys(), key=lambda x: ["Bad", "Good", "Best"].index(x))
    
    bars = plt.bar(categories_sorted, 
                  [category_mean_iou[cat] for cat in categories_sorted],
                  color=[category_colors[cat] for cat in categories_sorted])
    
    # Add count labels
    for i, cat in enumerate(categories_sorted):
        count = np.sum(categories_array == cat)
        plt.text(i, category_mean_iou[cat] + 0.02, f"n={count}", 
                 ha='center', va='bottom', fontweight='bold')
    
    plt.title('Mean IoU by Category')
    plt.ylabel('IoU Score')
    plt.ylim(0, 1.0)
    
    # Bar chart for Dice by Category
    plt.subplot(2, 2, 4)
    category_mean_dice = {cat: np.mean(dice_array[categories_array == cat]) for cat in np.unique(categories_array)}
    
    bars = plt.bar(categories_sorted, 
                  [category_mean_dice[cat] for cat in categories_sorted],
                  color=[category_colors[cat] for cat in categories_sorted])
    
    # Add count labels
    for i, cat in enumerate(categories_sorted):
        count = np.sum(categories_array == cat)
        plt.text(i, category_mean_dice[cat] + 0.02, f"n={count}", 
                 ha='center', va='bottom', fontweight='bold')
    
    plt.title('Mean Dice by Category')
    plt.ylabel('Dice Score')
    plt.ylim(0, 1.0)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'score_distributions.png'), dpi=300)
    plt.close()
    
    # 2. Scatter plot of IoU vs Dice with category coloring
    plt.figure(figsize=(10, 8))
    for category in ["Bad", "Good", "Best"]:
        mask = categories_array == category
        if np.any(mask):
            plt.scatter(iou_array[mask], dice_array[mask], 
                       color=category_colors[category], alpha=0.7, 
                       label=f"{category} (n={np.sum(mask)})")
    
    plt.axhline(y=np.mean(dice_array), color='gray', linestyle='--', alpha=0.7, 
                label=f'Mean Dice: {np.mean(dice_array):.4f}')
    plt.axvline(x=np.mean(iou_array), color='gray', linestyle='--', alpha=0.7,
                label=f'Mean IoU: {np.mean(iou_array):.4f}')
    
    plt.title('IoU vs Dice Scores Colored by Category')
    plt.xlabel('IoU Score')
    plt.ylabel('Dice Score')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Add thresholds lines
    plt.axhline(y=0.7, color='blue', linestyle=':', alpha=0.5, 
                label='Good Threshold (0.7)')
    plt.axhline(y=0.85, color='green', linestyle=':', alpha=0.5,
                label='Best Threshold (0.85)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'iou_dice_scatter.png'), dpi=300)
    plt.close()

def try_get_device():
    """Safely get device (CUDA if available, otherwise CPU)."""
    if torch.cuda.is_available():
        try:
            # Test CUDA
            torch.tensor([1.0]).cuda()
            print("Initial GPU test successful with PYTORCH_NO_NVML=1")
            return torch.device("cuda")
        except Exception as e:
            print(f"Error initializing CUDA: {e}")
            print("Falling back to CPU")
            return torch.device("cpu")
    else:
        print("No CUDA available, using CPU")
        return torch.device("cpu")

def fix_tensor_shape(tensor):
    """Fix tensor shape for model input."""
    # For Mask R-CNN, input should be [C, H, W]
    if tensor.dim() == 4 and tensor.size(0) == 1:  # [1, C, H, W]
        tensor = tensor.squeeze(0)  # Remove batch dimension
    return tensor

def prepare_maskrcnn_target(mask, image_id, device):
    """Prepare target dictionary for Mask R-CNN."""
    # Ensure mask is binary and on the correct device
    binary_mask = (mask > 0.5).float()
    
    # Find if there are any objects in the mask
    if binary_mask.sum() > 0:
        # Get bounding box from mask
        mask_np = binary_mask.squeeze().cpu().numpy()
        rows = np.any(mask_np, axis=1)
        cols = np.any(mask_np, axis=0)
        
        if rows.any() and cols.any():
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            
            # Add padding to prevent tiny boxes
            pad = 2
            rmin = max(0, rmin - pad)
            rmax = min(mask_np.shape[0] - 1, rmax + pad)
            cmin = max(0, cmin - pad)
            cmax = min(mask_np.shape[1] - 1, cmax + pad)
            
            boxes = torch.tensor([[cmin, rmin, cmax, rmax]], dtype=torch.float32, device=device)
            labels = torch.tensor([1], dtype=torch.int64, device=device)  # 1 for foreground
            
            # Reshape the mask for the model
            masks = binary_mask.unsqueeze(0)  # [1, H, W]
        else:
            # Empty mask
            boxes = torch.zeros((0, 4), dtype=torch.float32, device=device)
            labels = torch.zeros(0, dtype=torch.int64, device=device)
            masks = torch.zeros((0, mask.size(-2), mask.size(-1)), dtype=torch.float32, device=device)
    else:
        # Empty mask
        boxes = torch.zeros((0, 4), dtype=torch.float32, device=device)
        labels = torch.zeros(0, dtype=torch.int64, device=device)
        masks = torch.zeros((0, mask.size(-2), mask.size(-1)), dtype=torch.float32, device=device)
    
    return {
        'boxes': boxes,
        'labels': labels,
        'image_id': torch.tensor([image_id], device=device),
        'masks': masks
    }

def evaluate_model_simple(model, test_images, test_masks, device, output_dir='visualization_results'):
    """
    Simplified evaluation function that calculates metrics on test images,
    avoiding error-prone prediction stage.
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    print("Running simplified evaluation...")
    model.eval()
    
    iou_scores = []
    dice_scores = []
    categories = []
    
    with torch.no_grad():
        # Process test images one by one to avoid batch processing issues
        for i in tqdm(range(len(test_images)), desc="Evaluating images"):
            try:
                # Prepare image and mask
                image = torch.tensor(test_images[i], dtype=torch.float32).unsqueeze(0)
                mask = torch.tensor(test_masks[i], dtype=torch.float32).unsqueeze(0)
                
                # Move to device
                image = image.to(device)
                mask = mask.to(device)
                
                # Fix tensor shape for model input
                image = fix_tensor_shape(image)
                
                # Create target for evaluation
                target = prepare_maskrcnn_target(mask, i, device)
                
                # Get predictions
                prediction = model([image])
                
                # Initialize predicted mask
                pred_mask = torch.zeros_like(mask.squeeze())
                
                # If there are predictions, get the mask with highest score
                if len(prediction[0]['masks']) > 0:
                    scores = prediction[0]['scores']
                    if len(scores) > 0:
                        best_mask_idx = scores.argmax().item()
                        pred_mask = prediction[0]['masks'][best_mask_idx].squeeze() > 0.5
                
                # Convert target mask to binary
                target_mask = mask.squeeze().bool()
                
                # Calculate metrics
                iou = calculate_iou(pred_mask.cpu(), target_mask.cpu())
                dice = calculate_dice(pred_mask.cpu(), target_mask.cpu())
                
                # Store metrics
                iou_scores.append(iou)
                dice_scores.append(dice)
                
                # Categorize prediction quality
                category = categorize_prediction(iou, dice)
                categories.append(category)
                
                # Save a subset of example visualizations (every 25th image)
                if i % 25 == 0:
                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    
                    # Original image
                    axes[0].imshow(image.cpu().squeeze().numpy(), cmap='gray')
                    axes[0].set_title('Original Image')
                    axes[0].axis('off')
                    
                    # Ground truth mask
                    axes[1].imshow(target_mask.cpu().numpy(), cmap='jet', alpha=0.7)
                    axes[1].set_title('Ground Truth Mask')
                    axes[1].axis('off')
                    
                    # Predicted mask
                    axes[2].imshow(image.cpu().squeeze().numpy(), cmap='gray')
                    axes[2].imshow(pred_mask.cpu().numpy(), cmap='jet', alpha=0.7)
                    axes[2].set_title(f'Prediction ({category}: IoU={iou:.4f}, Dice={dice:.4f})')
                    axes[2].axis('off')
                    
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'sample_{i}_{category}.png'), dpi=150)
                    plt.close(fig)
                
            except Exception as e:
                print(f"Error processing image {i}: {e}")
                continue
    
    # Calculate overall metrics
    mean_iou = np.mean(iou_scores) if iou_scores else 0.0
    mean_dice = np.mean(dice_scores) if dice_scores else 0.0
    
    # Save metrics to a file
    metrics_path = os.path.join(output_dir, 'metrics_summary.json')
    with open(metrics_path, 'w') as f:
        json.dump({
            'mean_iou': float(mean_iou),
            'mean_dice': float(mean_dice),
            'category_counts': {
                'Best': categories.count("Best"),
                'Good': categories.count("Good"),
                'Bad': categories.count("Bad")
            }
        }, f, indent=4)
        
    # Also save individual scores for statistical analysis
    individual_metrics_path = os.path.join(output_dir, 'evaluation_metrics.json')
    with open(individual_metrics_path, 'w') as f:
        json.dump({
            'iou_scores': [float(score) for score in iou_scores],
            'dice_scores': [float(score) for score in dice_scores]
        }, f, indent=4)
    print(f"Individual metrics saved to {individual_metrics_path}")
    
    # Print metrics
    print(f"\nEvaluation Results:")
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Mean Dice Coefficient: {mean_dice:.4f}")
    print(f"Categories: Best: {categories.count('Best')}, "
          f"Good: {categories.count('Good')}, "
          f"Bad: {categories.count('Bad')}")
    
    # Create distribution plots
    create_distribution_plots(iou_scores, dice_scores, categories, output_dir)
    
    return {
        'mean_iou': mean_iou,
        'mean_dice': mean_dice,
        'iou_scores': iou_scores,
        'dice_scores': dice_scores,
        'categories': categories
    }

def main():
    """Main function to evaluate the model and generate visualizations."""
    # Set device
    os.environ['PYTORCH_NO_NVML'] = '1'  # Prevent NVML initialization issues
    device = try_get_device()
    print(f"Using device: {device}")
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Test Mask R-CNN and generate visualizations')
    parser.add_argument('--model_path', type=str, default='results_robust_64samples/best_maskrcnn_checkpoint.pth', 
                        help='Path to the model checkpoint')
    parser.add_argument('--output_dir', type=str, default='visualization_results', 
                        help='Directory to save visualization results')
    parser.add_argument('--test_ratio', type=float, default=0.1, 
                       help='Ratio of data to use for testing')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    model = MaskRCNNWrapper(num_classes=2, pretrained=False).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')} with validation loss {checkpoint.get('val_loss', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded model state dictionary")
    
    # Set model to evaluation mode
    model.eval()
    
    # Load data
    print("Loading test data...")
    # Define data paths
    t1_folder = '/home/sanjida/Combined_Dataset/T1_images'
    mask_folder = '/home/sanjida/Combined_Dataset/brain_masks'
    
    # Load data
    image_volumes, mask_volumes = load_data(t1_folder, mask_folder)
    
    # Create a test split
    test_size = int(args.test_ratio * len(image_volumes))
    test_image_volumes = image_volumes[-test_size:]
    test_mask_volumes = mask_volumes[-test_size:]
    
    print(f"Number of test volumes: {len(test_image_volumes)}")
    
    # Process slices - specifically use sagittal slices to match training
    print("Processing sagittal test slices...")
    test_images, test_masks = process_slices(test_image_volumes, test_mask_volumes, plane='sagittal')
    print(f"Number of test slices: {len(test_images)}")
    
    # Evaluate model using our simplified approach
    results = evaluate_model_simple(model, test_images, test_masks, device, args.output_dir)
    
    print(f"Evaluation complete. Results saved to {args.output_dir}")

if __name__ == '__main__':
    main()
