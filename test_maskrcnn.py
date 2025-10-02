import os
import argparse
import json
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from mask_rcnn import MaskRCNNWrapper
from data_processing import load_data, process_slices, create_dataloaders
# Import utilities from the new utility module instead of train_maskrcnn
from mask_rcnn_utils import move_target_to_device, get_bounding_box, prepare_maskrcnn_target

def calculate_iou(pred_mask, target_mask):
    """
    Calculate Intersection over Union between prediction and target mask.
    
    Args:
        pred_mask (torch.Tensor): Predicted binary mask
        target_mask (torch.Tensor): Target binary mask
        
    Returns:
        float: IoU score
    """
    pred_mask = pred_mask.bool()
    target_mask = target_mask.bool()
    
    intersection = (pred_mask & target_mask).sum().float()
    union = (pred_mask | target_mask).sum().float()
    
    if union == 0:
        return 0.0
    
    return (intersection / union).item()

def calculate_dice(pred_mask, target_mask):
    """
    Calculate Dice coefficient between prediction and target mask.
    
    Args:
        pred_mask (torch.Tensor): Predicted binary mask
        target_mask (torch.Tensor): Target binary mask
        
    Returns:
        float: Dice coefficient
    """
    pred_mask = pred_mask.float().flatten()
    target_mask = target_mask.float().flatten()
    
    smooth = 1e-5
    intersection = (pred_mask * target_mask).sum()
    
    return ((2. * intersection + smooth) / 
            (pred_mask.sum() + target_mask.sum() + smooth)).item()

def evaluate_model(model, test_loader, device, output_dir='results/model_evaluation'):
    """
    Evaluate Mask R-CNN model on test dataset.
    
    Args:
        model (MaskRCNNWrapper): The model to evaluate
        test_loader (DataLoader): Test dataset loader
        device (torch.device): Device to use for inference
        output_dir (str): Directory to save visualization results
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    model.eval()
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Store metrics
    iou_scores = []
    dice_scores = []
    
    # Process test samples
    with torch.no_grad():
        for i, (images, masks) in enumerate(tqdm(test_loader, desc='Evaluating')):
            # Convert list of tensors to appropriate format
            images = [img.to(device) for img in images]
            
            # Get predictions
            predictions = model(images)
            
            # Process each image in the batch
            for j, prediction in enumerate(predictions):
                # Get the predicted mask (if there are predictions)
                pred_mask = torch.zeros_like(masks[j].squeeze(0))
                if 'masks' in prediction and len(prediction['masks']) > 0:
                    # Get the mask with highest score
                    best_mask_idx = prediction['scores'].argmax().item()
                    pred_mask = prediction['masks'][best_mask_idx].squeeze(0) > 0.5
                
                # Convert target mask to binary
                target_mask = masks[j].squeeze(0).bool()
                
                # Calculate metrics
                iou = calculate_iou(pred_mask.cpu(), target_mask.cpu())
                dice = calculate_dice(pred_mask.cpu(), target_mask.cpu())
                
                iou_scores.append(iou)
                dice_scores.append(dice)
                
                # Save visualization for a subset of images
                if i % 20 == 0 and j == 0:  # Save every 20th batch, first image
                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    
                    # Original image - ensure it's properly squeezed to 2D
                    img_np = images[j].cpu().squeeze().numpy()
                    axes[0].imshow(img_np, cmap='gray')
                    axes[0].set_title('Original Image')
                    axes[0].axis('off')
                    
                    # Ground truth mask - ensure it's properly squeezed to 2D
                    mask_np = target_mask.cpu().squeeze().numpy()
                    axes[1].imshow(mask_np, cmap='jet', alpha=0.7)
                    axes[1].set_title('Ground Truth Mask')
                    axes[1].axis('off')
                    
                    # Predicted mask - ensure it's properly squeezed to 2D
                    pred_np = pred_mask.cpu().squeeze().numpy()
                    axes[2].imshow(img_np, cmap='gray')
                    axes[2].imshow(pred_np, cmap='jet', alpha=0.7)
                    axes[2].set_title(f'Prediction (IoU: {iou:.4f}, Dice: {dice:.4f})')
                    axes[2].axis('off')
                    
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'sample_{i}.png'), dpi=150)
                    plt.close()
    
    # Calculate overall metrics
    mean_iou = np.mean(iou_scores)
    mean_dice = np.mean(dice_scores)
    
    # Save metrics summary
    with open(os.path.join(output_dir, 'metrics_summary.txt'), 'w') as f:
        f.write(f"Mean IoU: {mean_iou:.4f}\n")
        f.write(f"Mean Dice Coefficient: {mean_dice:.4f}\n")
    
    # Print metrics
    print(f"\nEvaluation Results:")
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Mean Dice Coefficient: {mean_dice:.4f}")
    
    return {
        'mean_iou': mean_iou,
        'mean_dice': mean_dice,
        'iou_scores': iou_scores,
        'dice_scores': dice_scores
    }

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Test Mask R-CNN for brain extraction')
    parser.add_argument('--model_path', type=str, default='results_new_dataset/best_maskrcnn_checkpoint.pth', 
                        help='Path to the model checkpoint for testing')
    parser.add_argument('--output_dir', type=str, default='results_maskrcnn', 
                        help='Directory to save visualization results')
    parser.add_argument('--test_ratio', type=float, default=0.15, 
                       help='Ratio of data to use for testing (default: 0.15, same as in simple_test_visualization.py)')
    args = parser.parse_args()
    
    # Set device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using device: {device}")
    else:
        device = torch.device('cpu')
        print(f"CUDA not available, using device: {device}")
    
    # Load model
    model = MaskRCNNWrapper(num_classes=2, pretrained=False).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location=device)
    
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    elif 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded model state dictionary")
    
    # Set model to evaluation mode
    model.eval()
    
    # Define data paths
    t1_folder = '/home/sanjida/Combined_Dataset/T1_images'
    mask_folder = '/home/sanjida/Combined_Dataset/brain_masks'
    
    # Load data (same approach as simple_test_visualization.py)
    print("Loading test data...")
    image_volumes, mask_volumes = load_data(t1_folder, mask_folder)
    
    # Split data into train and test sets
    total_volumes = len(image_volumes)
    test_size = max(1, int(total_volumes * args.test_ratio))
    indices = list(range(total_volumes))
    random.shuffle(indices)
    test_indices = indices[:test_size]
    
    # Get the filenames of the test volumes for reference
    t1_image_files = sorted([f for f in os.listdir(t1_folder) if f.endswith('.nii') or f.endswith('.nii.gz')])
    test_volume_names = [t1_image_files[i] for i in test_indices]
    
    print("Test volumes selected:")
    for i, vol_name in enumerate(test_volume_names):
        print(f"  {i+1}. {vol_name} (dataset index: {test_indices[i]})")
    
    test_image_volumes = [image_volumes[i] for i in test_indices]
    test_mask_volumes = [mask_volumes[i] for i in test_indices]
    
    print(f"Number of test volumes: {len(test_image_volumes)}")
    
    # Process slices - specifically use sagittal slices to match training
    print("Processing sagittal test slices...")
    test_images, test_masks = process_slices(test_image_volumes, test_mask_volumes, plane='sagittal')
    print(f"Number of test slices: {len(test_images)}")
    
    # Create a custom collate function for the data loader
    def collate_fn(batch):
        """Custom collate function that correctly formats data for Mask R-CNN."""
        images = []
        masks = []
        
        for item in batch:
            image, mask = item
            images.append(image)
            masks.append(mask)
        
        return images, masks

    # Create custom dataset class
    class BrainMRIDataset(torch.utils.data.Dataset):
        """Dataset class for Brain MRI data."""
        def __init__(self, images, masks):
            self.images = images
            self.masks = masks
            
        def __len__(self):
            return len(self.images)
        
        def __getitem__(self, idx):
            # Convert to tensor if not already
            if not isinstance(self.images[idx], torch.Tensor):
                image = torch.tensor(self.images[idx], dtype=torch.float32).unsqueeze(0)
            else:
                image = self.images[idx]
                
            if not isinstance(self.masks[idx], torch.Tensor):
                mask = torch.tensor(self.masks[idx], dtype=torch.float32).unsqueeze(0)
            else:
                mask = self.masks[idx]
                
            # Ensure tensor has the right shape [C, H, W]
            if image.dim() > 3:
                image = image.squeeze(0)
                
            return image, mask
    
    # Create custom data loader
    dataset = BrainMRIDataset(test_images, test_masks)
    test_loader = torch.utils.data.DataLoader(
        dataset, batch_size=4, shuffle=False, collate_fn=collate_fn
    )
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Evaluate model
    results = evaluate_model(model, test_loader, device, args.output_dir)
    
    print(f"\nEvaluation Results:")
    print(f"Mean IoU: {results['mean_iou']:.4f}")
    print(f"Mean Dice Coefficient: {results['mean_dice']:.4f}")
    print(f"Evaluation completed. Results saved to '{args.output_dir}' directory.")

if __name__ == '__main__':
    main()
