"""
Enhanced Evaluation Script for Brain MRI Segmentation
Adds:
1. Stratified train/test split (balanced by dataset source)
2. External validation support
3. Statistical significance testing
"""
import os
import json
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict
import argparse

# Import your existing modules
from mask_rcnn import MaskRCNNWrapper
from data_processing import load_data, process_slices
from mask_rcnn_utils import prepare_maskrcnn_target

def calculate_metrics(true_mask, pred_mask):
    """
    Calculate Intersection over Union (IoU) and Dice coefficient for masks.
    
    Args:
        true_mask: Ground truth binary mask
        pred_mask: Predicted binary mask
        
    Returns:
        iou, dice: Tuple of metrics
    """
    # Convert to boolean masks
    true_mask = true_mask.astype(bool)
    pred_mask = pred_mask.astype(bool)
    
    # Calculate intersection and union
    intersection = np.logical_and(true_mask, pred_mask).sum()
    union = np.logical_or(true_mask, pred_mask).sum()
    
    # Calculate IoU
    iou = intersection / union if union > 0 else 0.0
    
    # Calculate Dice coefficient: 2*|A∩B|/(|A|+|B|)
    dice = (2 * intersection) / (true_mask.sum() + pred_mask.sum()) if (true_mask.sum() + pred_mask.sum()) > 0 else 0.0
    
    return iou, dice

def create_stratified_split(image_volumes, mask_volumes, t1_files, test_ratio=0.15, external_test_path=None):
    """
    Create a stratified train/test split based on dataset source.
    
    Args:
        image_volumes: List of image volumes
        mask_volumes: List of mask volumes
        t1_files: List of T1 filenames
        test_ratio: Proportion of data to use for testing
        external_test_path: Path to external test dataset (optional)
        
    Returns:
        train_image_volumes, train_mask_volumes, test_image_volumes, test_mask_volumes,
        train_files, test_files
    """
    # Step 1: Determine dataset source for each file (original vs. new resampled)
    sources = []
    for filename in t1_files:
        # This is a simple heuristic - adjust based on your actual filename patterns
        if 'new' in filename.lower() or int(filename.split('_')[-1].split('.')[0]) > 33:
            sources.append('new_dataset')
        else:
            sources.append('original_dataset')
    
    print(f"Dataset composition: Original={sources.count('original_dataset')}, New={sources.count('new_dataset')}")
    
    # Step 2: Create stratified split
    indices = list(range(len(image_volumes)))
    
    # Use scikit-learn's StratifiedKFold for stratified sampling
    skf = StratifiedKFold(n_splits=int(1/test_ratio), shuffle=True, random_state=42)
    train_indices, test_indices = next(skf.split(indices, sources))
    
    # Create the stratified splits
    train_image_volumes = [image_volumes[i] for i in train_indices]
    train_mask_volumes = [mask_volumes[i] for i in train_indices]
    train_files = [t1_files[i] for i in train_indices]
    
    test_image_volumes = [image_volumes[i] for i in test_indices]
    test_mask_volumes = [mask_volumes[i] for i in test_indices]
    test_files = [t1_files[i] for i in test_indices]
    
    # Step 3: If external test set is provided, use it instead
    if external_test_path and os.path.exists(external_test_path):
        print(f"Loading external test set from {external_test_path}")
        ext_t1_dir = os.path.join(external_test_path, 'T1_images')
        ext_mask_dir = os.path.join(external_test_path, 'brain_masks')
        
        if os.path.exists(ext_t1_dir) and os.path.exists(ext_mask_dir):
            ext_image_volumes, ext_mask_volumes = load_data(ext_t1_dir, ext_mask_dir)
            ext_files = sorted([f for f in os.listdir(ext_t1_dir) if f.endswith(('.nii', '.nii.gz'))])
            
            print(f"External test set: {len(ext_image_volumes)} volumes")
            
            # Replace internal test set with external test set
            test_image_volumes = ext_image_volumes
            test_mask_volumes = ext_mask_volumes
            test_files = ext_files
    
    # Print dataset split statistics
    print(f"Training set: {len(train_image_volumes)} volumes")
    print(f"Test set: {len(test_image_volumes)} volumes")
    
    return (train_image_volumes, train_mask_volumes, test_image_volumes, 
            test_mask_volumes, train_files, test_files)

def bootstrap_confidence_intervals(scores, n_bootstrap=1000, confidence=0.95):
    """
    Calculate bootstrap confidence intervals for a list of scores.
    
    Args:
        scores: List of metric scores
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level (e.g. 0.95 for 95% confidence)
        
    Returns:
        mean, lower_bound, upper_bound
    """
    scores_array = np.array(scores)
    bootstrapped_means = []
    
    for _ in range(n_bootstrap):
        # Sample with replacement
        sample_indices = np.random.choice(len(scores_array), len(scores_array), replace=True)
        sample = scores_array[sample_indices]
        bootstrapped_means.append(np.mean(sample))
    
    # Calculate confidence interval
    alpha = (1 - confidence) / 2
    lower_percentile = alpha * 100
    upper_percentile = (1 - alpha) * 100
    
    mean_score = np.mean(scores_array)
    lower_bound, upper_bound = np.percentile(bootstrapped_means, [lower_percentile, upper_percentile])
    
    return mean_score, lower_bound, upper_bound

def evaluate_with_statistics(model, test_images, test_masks, device, output_dir):
    """
    Evaluate the model on test data and compute statistical metrics.
    
    Args:
        model: Mask R-CNN model
        test_images: List of test images
        test_masks: List of test masks
        device: Torch device
        output_dir: Directory to save results
        
    Returns:
        Dictionary of results with statistics
    """
    model.eval()
    
    iou_scores = []
    dice_scores = []
    
    print("Running statistical evaluation...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Dictionary to store slices by quality category
    categories = {
        'best': [],  # IoU > 0.85
        'good': [],  # 0.7 <= IoU <= 0.85
        'bad': []    # IoU < 0.7
    }
    
    with torch.no_grad():
        for i in tqdm(range(len(test_images)), desc="Evaluating images"):
            img_slice = test_images[i]
            mask_slice = test_masks[i]
            
            # Prepare image tensor in the format expected by Mask R-CNN
            # Need [C, H, W] format - C=1 for grayscale
            image_tensor = torch.from_numpy(img_slice).float().unsqueeze(0)  # Add channel dim [1, H, W]
            image_tensor = image_tensor.to(device)
            
            # Mask R-CNN expects a list of tensors, not a batch
            image_list = [image_tensor]
            
            # Run inference with just the image
            with torch.no_grad():
                prediction = model(image_list)
                
            # Process prediction to get mask
            pred_masks = prediction[0]['masks'].cpu().numpy()
            
            if pred_masks.shape[0] > 0:
                # Combine masks if multiple are predicted
                pred_mask_combined = np.max(pred_masks, axis=0).squeeze()
                pred_mask_binary = (pred_mask_combined > 0.5).astype(np.uint8)
            else:
                # If no mask is predicted, create an empty one
                pred_mask_binary = np.zeros_like(mask_slice)
            
            # Calculate metrics
            iou, dice = calculate_metrics(mask_slice, pred_mask_binary)
            iou_scores.append(iou)
            dice_scores.append(dice)
            
            # Categorize result
            if iou > 0.85:
                categories['best'].append(i)
            elif iou >= 0.7:
                categories['good'].append(i)
            else:
                categories['bad'].append(i)
                
            # Skip the rest of the loop - we've already processed the prediction
            continue
            
            # Move target to device if not already there
            if device.type != 'cpu':
                targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in target.items()}]
            else:
                targets = [target]
            
            # Get model prediction
            prediction = model(image_tensor, targets)
            
            # Process prediction to get mask
            pred_masks = prediction[0]['masks'].cpu().numpy()
            
            if pred_masks.shape[0] > 0:
                # Combine masks if multiple are predicted
                pred_mask_combined = np.max(pred_masks, axis=0).squeeze()
                pred_mask_binary = (pred_mask_combined > 0.5).astype(np.uint8)
            else:
                # If no mask is predicted, create an empty one
                pred_mask_binary = np.zeros_like(mask_slice)
            
            # Calculate metrics
            iou, dice = calculate_metrics(mask_slice, pred_mask_binary)
            iou_scores.append(iou)
            dice_scores.append(dice)
            
            # Categorize result
            if iou > 0.85:
                categories['best'].append(i)
            elif iou >= 0.7:
                categories['good'].append(i)
            else:
                categories['bad'].append(i)
    
    # Calculate basic statistics
    mean_iou = np.mean(iou_scores)
    std_iou = np.std(iou_scores)
    mean_dice = np.mean(dice_scores)
    std_dice = np.std(dice_scores)
    
    # Calculate bootstrap confidence intervals (95%)
    iou_mean, iou_lower, iou_upper = bootstrap_confidence_intervals(iou_scores)
    dice_mean, dice_lower, dice_upper = bootstrap_confidence_intervals(dice_scores)
    
    # Categorization results with confidence intervals
    category_counts = {cat: len(indices) for cat, indices in categories.items()}
    category_percentages = {cat: 100 * len(indices) / len(test_images) for cat, indices in categories.items()}
    
    # Bootstrap confidence intervals for category percentages
    category_ci = {}
    for cat in categories.keys():
        # Create binary array (1 if in category, 0 if not)
        cat_binary = np.zeros(len(test_images))
        cat_binary[categories[cat]] = 1
        _, lower, upper = bootstrap_confidence_intervals(cat_binary)
        category_ci[cat] = (lower * 100, upper * 100)
    
    # Compile results
    results = {
        'iou_scores': iou_scores,
        'dice_scores': dice_scores,
        'statistics': {
            'iou': {
                'mean': float(mean_iou),
                'std': float(std_iou),
                'ci_lower': float(iou_lower),
                'ci_upper': float(iou_upper)
            },
            'dice': {
                'mean': float(mean_dice),
                'std': float(std_dice),
                'ci_lower': float(dice_lower),
                'ci_upper': float(dice_upper)
            }
        },
        'categories': {
            cat: {
                'count': count,
                'percentage': category_percentages[cat],
                'ci_lower': category_ci[cat][0],
                'ci_upper': category_ci[cat][1]
            } for cat, count in category_counts.items()
        }
    }
    
    # Print results
    print("\nEnhanced Evaluation Results:")
    print(f"Mean IoU: {mean_iou:.4f} ± {std_iou:.4f} (95% CI: {iou_lower:.4f}-{iou_upper:.4f})")
    print(f"Mean Dice: {mean_dice:.4f} ± {std_dice:.4f} (95% CI: {dice_lower:.4f}-{dice_upper:.4f})")
    print("\nPrediction Quality Categories:")
    for cat in ['best', 'good', 'bad']:
        ci_lower, ci_upper = category_ci[cat]
        print(f"{cat.capitalize()}: {category_counts[cat]} slices ({category_percentages[cat]:.1f}%, 95% CI: {ci_lower:.1f}%-{ci_upper:.1f}%)")
    
    # Save detailed results to JSON
    metrics_path = os.path.join(output_dir, 'statistical_evaluation.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    # Generate enhanced visualizations
    create_enhanced_visualizations(iou_scores, dice_scores, results, output_dir)
    
    return results

def create_enhanced_visualizations(iou_scores, dice_scores, results, output_dir):
    """Create enhanced visualizations with statistical information."""
    plt.style.use('seaborn-whitegrid')
    
    # Distribution plots with confidence intervals
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # IoU Distribution
    sns.histplot(iou_scores, bins=30, kde=True, ax=ax1, color='dodgerblue')
    ax1.set_title('Distribution of IoU Scores', fontsize=16)
    ax1.set_xlabel('IoU Score', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    
    # Add mean and CI lines
    iou_stats = results['statistics']['iou']
    ax1.axvline(iou_stats['mean'], color='r', linestyle='-', 
                label=f'Mean IoU: {iou_stats["mean"]:.4f}')
    ax1.axvline(iou_stats['ci_lower'], color='r', linestyle='--', 
                label=f'95% CI: ({iou_stats["ci_lower"]:.4f}-{iou_stats["ci_upper"]:.4f})')
    ax1.axvline(iou_stats['ci_upper'], color='r', linestyle='--')
    ax1.legend()
    
    # Dice Distribution
    sns.histplot(dice_scores, bins=30, kde=True, ax=ax2, color='darkorange')
    ax2.set_title('Distribution of Dice Scores', fontsize=16)
    ax2.set_xlabel('Dice Score', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    
    # Add mean and CI lines
    dice_stats = results['statistics']['dice']
    ax2.axvline(dice_stats['mean'], color='r', linestyle='-', 
                label=f'Mean Dice: {dice_stats["mean"]:.4f}')
    ax2.axvline(dice_stats['ci_lower'], color='r', linestyle='--', 
                label=f'95% CI: ({dice_stats["ci_lower"]:.4f}-{dice_stats["ci_upper"]:.4f})')
    ax2.axvline(dice_stats['ci_upper'], color='r', linestyle='--')
    ax2.legend()
    
    plt.suptitle('Model Performance with Statistical Confidence', fontsize=20, y=1.02)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'statistical_distributions.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Statistical distribution plots saved to {plot_path}")
    
    # Category visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    
    categories = ['Best', 'Good', 'Bad']
    counts = [results['categories'][cat.lower()]['count'] for cat in categories]
    percentages = [results['categories'][cat.lower()]['percentage'] for cat in categories]
    
    # Calculate error bars for confidence intervals
    yerr = np.array([
        [percentages[i] - results['categories'][cat.lower()]['ci_lower'] for i, cat in enumerate(categories)],
        [results['categories'][cat.lower()]['ci_upper'] - percentages[i] for i, cat in enumerate(categories)]
    ])
    
    # Create bar chart
    bars = ax.bar(categories, percentages, color=['green', 'blue', 'red'])
    
    # Add error bars
    ax.errorbar(
        x=np.arange(len(categories)),
        y=percentages,
        yerr=yerr,
        fmt='none',
        capsize=5,
        color='black'
    )
    
    # Add count labels
    for i, (bar, count, percentage) in enumerate(zip(bars, counts, percentages)):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            percentage + 3,
            f"{count} ({percentage:.1f}%)",
            ha='center',
            va='bottom',
            fontweight='bold'
        )
    
    ax.set_title('Prediction Quality Categories with 95% Confidence Intervals', fontsize=16)
    ax.set_ylabel('Percentage of Test Slices', fontsize=12)
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    category_plot_path = os.path.join(output_dir, 'category_statistics.png')
    plt.savefig(category_plot_path, dpi=300, bbox_inches='tight')
    print(f"Category statistics plot saved to {category_plot_path}")

def main():
    """Main function to run enhanced evaluation."""
    parser = argparse.ArgumentParser(description='Enhanced Evaluation with Statistical Analysis')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model checkpoint.')
    parser.add_argument('--t1_dir', type=str, default='/home/sanjida/Combined_Dataset/T1_images', help='Directory containing T1 images.')
    parser.add_argument('--mask_dir', type=str, default='/home/sanjida/Combined_Dataset/brain_masks', help='Directory containing masks.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save evaluation results.')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='Ratio of data to use for testing.')
    parser.add_argument('--external_test', type=str, default=None, help='Path to external test dataset (optional).')
    parser.add_argument('--plane', type=str, default='sagittal', choices=['sagittal', 'coronal', 'axial'], 
                        help='Slice orientation to use.')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load model
    model = MaskRCNNWrapper(num_classes=2)
    
    # Load checkpoint - handle different checkpoint formats
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # Check if the checkpoint contains a full training state or just model weights
    if 'model_state_dict' in checkpoint:
        print("Loading model from full checkpoint...")
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("Loading model from weights-only checkpoint...")
        model.load_state_dict(checkpoint)
        
    model.to(device)
    model.eval()
    
    # Load data
    print("Loading data volumes...")
    image_volumes, mask_volumes = load_data(args.t1_dir, args.mask_dir)
    t1_files = sorted([f for f in os.listdir(args.t1_dir) if f.endswith(('.nii', '.nii.gz'))])
    
    # Create stratified train/test split
    _, _, test_image_volumes, test_mask_volumes, _, test_files = create_stratified_split(
        image_volumes, mask_volumes, t1_files, 
        test_ratio=args.test_ratio, external_test_path=args.external_test
    )
    
    # Process slices in specified orientation
    print(f"Processing {args.plane} test slices...")
    test_images, test_masks = process_slices(test_image_volumes, test_mask_volumes, plane=args.plane)
    print(f"Number of test slices: {len(test_images)}")
    
    # Run enhanced evaluation
    results = evaluate_with_statistics(model, test_images, test_masks, device, args.output_dir)
    print(f"Enhanced evaluation complete. Results saved to {args.output_dir}")

if __name__ == '__main__':
    main()
