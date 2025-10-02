#!/usr/bin/env python3
# Robust training script with improved bounding box handling
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import argparse
import sys

# Disable NVML usage by PyTorch to avoid GPU initialization errors
os.environ['PYTORCH_NO_NVML'] = '1'

# Import local modules
from data_processing import load_data, process_slices, create_dataloaders
from mask_rcnn import MaskRCNNWrapper

def get_bounding_box_with_validation(mask, min_size=10):
    """
    Calculate bounding box coordinates for a binary mask,
    ensuring the box always has positive width and height.
    
    Args:
        mask: Binary mask tensor
        min_size: Minimum size for width and height to ensure valid boxes
        
    Returns:
        list: [xmin, ymin, xmax, ymax] coordinates
    """
    # Find non-zero indices (where mask == 1)
    rows = torch.any(mask, dim=1)
    cols = torch.any(mask, dim=0)
    
    # If mask is empty (no foreground pixels)
    if not torch.any(rows) or not torch.any(cols):
        # Return a small default box in the center
        h, w = mask.shape
        center_h, center_w = h // 2, w // 2
        half_size = min_size // 2
        return [
            center_w - half_size, 
            center_h - half_size,
            center_w + half_size, 
            center_h + half_size
        ]
    
    # Find min and max indices
    row_indices = torch.where(rows)[0]
    col_indices = torch.where(cols)[0]
    
    ymin, ymax = row_indices[0], row_indices[-1]
    xmin, xmax = col_indices[0], col_indices[-1]
    
    # Ensure minimum size
    if ymax - ymin < min_size:
        # Center the box and expand to minimum size
        center = (ymax + ymin) // 2
        ymin = center - min_size // 2
        ymax = center + min_size // 2
        
    if xmax - xmin < min_size:
        # Center the box and expand to minimum size
        center = (xmax + xmin) // 2
        xmin = center - min_size // 2
        xmax = center + min_size // 2
    
    # Ensure coordinates are within image bounds
    h, w = mask.shape
    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(w - 1, xmax)
    ymax = min(h - 1, ymax)
    
    # Final validation to guarantee positive width and height
    if xmax <= xmin:
        xmax = xmin + min_size
    if ymax <= ymin:
        ymax = ymin + min_size
        
    return [int(xmin), int(ymin), int(xmax), int(ymax)]

def prepare_maskrcnn_target_robust(image, mask, device=None):
    """
    Prepare target dictionary for Mask R-CNN training with robust bounding box extraction.
    
    Args:
        image: Image tensor of shape [H, W]
        mask: Mask tensor of shape [H, W]
        device: Device to put tensors on
        
    Returns:
        target: Dictionary with keys: boxes, labels, masks, image_id
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Convert image and mask to proper shape for Mask R-CNN
    C, H, W = 1, image.shape[0], image.shape[1]
    mask = mask.bool()  # Ensure mask is boolean
    
    # Skip if mask is empty (all zeros)
    if not mask.any():
        # Return empty target
        return {
            'boxes': torch.zeros((0, 4), dtype=torch.float32, device=device),
            'labels': torch.zeros((0,), dtype=torch.int64, device=device),
            'masks': torch.zeros((0, H, W), dtype=torch.uint8, device=device),
            'image_id': torch.tensor([0], device=device)
        }
    
    # Get robust bounding box from mask
    bbox = get_bounding_box_with_validation(mask)
    
    # Double-check that box has positive height and width
    xmin, ymin, xmax, ymax = bbox
    if xmax <= xmin:
        xmax = xmin + 10
    if ymax <= ymin:
        ymax = ymin + 10
    
    # Convert to proper format: [x1, y1, x2, y2]
    boxes = torch.tensor([[xmin, ymin, xmax, ymax]], dtype=torch.float32, device=device)
    
    # Label (1 for brain)
    labels = torch.tensor([1], dtype=torch.int64, device=device)
    
    # Convert mask to proper shape [N, H, W] where N is number of instances (1 in this case)
    masks = mask.unsqueeze(0).to(device)
    
    # Random image_id
    image_id = torch.tensor([0], device=device)
    
    # Create target dictionary
    target = {
        'boxes': boxes,
        'labels': labels,
        'masks': masks,
        'image_id': image_id
    }
    
    return target

def collate_fn(batch):
    """Custom collate function for the DataLoader."""
    return tuple(zip(*batch))

def evaluate_model(model, val_loader, device, epoch=0):
    """Evaluate the model on the validation set."""
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for idx, (images, masks) in enumerate(val_loader):
            # Move data to device and prepare targets in the proper format for Mask R-CNN
            images = [image.to(device) for image in images]
            targets = []
            
            # Prepare targets for each image-mask pair
            for i in range(len(images)):
                # Get the image and mask for this index
                image = images[i]
                mask = masks[i]
                
                # Prepare the target for Mask R-CNN using the robust helper function
                target = prepare_maskrcnn_target_robust(image.squeeze(0), mask.squeeze(0), device)
                targets.append(target)
            
            # Forward pass
            loss = model(images, targets)
            val_loss += sum(loss.values()).item()
    
    avg_val_loss = val_loss / len(val_loader)
    print(f'Validation Loss: {avg_val_loss:.4f}')
    return avg_val_loss

def visualize_loss(train_loss_history, val_loss_history, output_dir):
    """Visualize and save the training and validation loss curves."""
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss_history, label='Training Loss')
    plt.plot(val_loss_history, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Mask R-CNN Training and Validation Loss (Combined Dataset)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(output_dir, 'maskrcnn_loss_curves.png'), dpi=150)
    plt.close()

def train_model(model, train_loader, val_loader, optimizer, num_epochs, device, output_dir):
    """Train the Mask R-CNN model and save checkpoints."""
    # Initialize history trackers
    train_loss_history = []
    val_loss_history = []
    best_val_loss = float('inf')
    best_model_state = None
    
    # Create directories for output
    os.makedirs(output_dir, exist_ok=True)
    
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        
        # Create progress bar for this epoch
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for idx, (images, masks) in enumerate(progress_bar):
            try:
                # Move data to device and prepare targets in the proper format for Mask R-CNN
                images = [image.to(device) for image in images]
                targets = []
                
                # Prepare targets for each image-mask pair
                for i in range(len(images)):
                    # Get the image and mask for this index
                    image = images[i]
                    mask = masks[i]
                    
                    # Prepare the target for Mask R-CNN using the robust helper function
                    target = prepare_maskrcnn_target_robust(image.squeeze(0), mask.squeeze(0), device)
                    targets.append(target)
                
                # Zero gradients
                optimizer.zero_grad()
                
                # Forward pass
                loss = model(images, targets)
                total_loss = sum(loss.values())
                
                # Backward pass and optimize
                total_loss.backward()
                optimizer.step()
                
                # Update progress bar with current loss
                epoch_loss += total_loss.item()
                progress_bar.set_postfix({'loss': epoch_loss / (idx + 1)})
            except Exception as e:
                print(f"Error during training batch {idx}: {e}")
                continue
        
        # Calculate average training loss
        avg_train_loss = epoch_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)
        
        # Evaluate on validation set
        print(f"\nEvaluating on validation set...")
        avg_val_loss = evaluate_model(model, val_loader, device, epoch)
        val_loss_history.append(avg_val_loss)
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss
        }
        
        # Save the latest checkpoint
        torch.save(checkpoint, os.path.join(output_dir, 'latest_maskrcnn_checkpoint.pth'))
        
        # Check if this is the best model so far
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict()
            torch.save(checkpoint, os.path.join(output_dir, 'best_maskrcnn_checkpoint.pth'))
        
        # Visualize current loss curves
        visualize_loss(train_loss_history, val_loss_history, output_dir)
        
        print(f"Epoch {epoch+1}/{num_epochs} completed.")
        print(f"Training Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}")
        print(f"Best Validation Loss: {best_val_loss:.4f}")
        print('-' * 80)
    
    # Save final loss histories
    np.save(os.path.join(output_dir, 'maskrcnn_train_loss_history.npy'), np.array(train_loss_history))
    np.save(os.path.join(output_dir, 'maskrcnn_val_loss_history.npy'), np.array(val_loss_history))
    
    return best_model_state, best_val_loss, train_loss_history, val_loss_history

def main():
    # Try different GPU configurations to bypass NVML error
    try:
        # First attempt: Use PYTORCH_NO_NVML (set above)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # Test if GPU works with a small tensor operation
        test_tensor = torch.zeros(1).to(device)
        print(f"Initial GPU test successful with PYTORCH_NO_NVML=1")
    except Exception as e:
        print(f"First GPU attempt failed: {e}")
        try:
            # Second attempt: Set different CUDA device
            os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Try first GPU
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            test_tensor = torch.zeros(1).to(device)
            print(f"Second GPU test successful with CUDA_VISIBLE_DEVICES=0")
        except Exception as e:
            print(f"Second GPU attempt failed: {e}")
            try:
                # Third attempt: Disable CUDA cache allocation
                os.environ['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'
                torch.cuda.empty_cache()
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                test_tensor = torch.zeros(1).to(device)
                print(f"Third GPU test successful with PYTORCH_NO_CUDA_MEMORY_CACHING=1")
            except Exception as e:
                print(f"All GPU attempts failed, falling back to CPU: {e}")
                device = torch.device('cpu')
    
    print(f'Using device: {device}')
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train Mask R-CNN for brain extraction with robust bounding boxes')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=40, help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--output_dir', type=str, default='results_robust', help='Directory to save results')
    args = parser.parse_args()
    
    # Output directory
    output_dir = args.output_dir
    print(f'Results will be saved to: {output_dir}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Load and process data
    print('Loading and processing data...')
    t1_folder = '/home/sanjida/Combined_Dataset/T1_images'
    mask_folder = '/home/sanjida/Combined_Dataset/brain_masks'
    
    image_volumes, mask_volumes = load_data(t1_folder, mask_folder)
    # Use sagittal slices to match training
    image_slices, mask_slices = process_slices(image_volumes, mask_volumes, plane='sagittal')
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        image_slices,
        mask_slices,
        batch_size=args.batch_size
    )
    
    # Initialize model
    model = MaskRCNNWrapper(num_classes=2, pretrained=False).to(device)
    model.train(True)
    
    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    try:
        # Train model
        best_model_state, best_val_loss, train_loss_history, val_loss_history = train_model(
            model, 
            train_loader, 
            val_loader, 
            optimizer, 
            num_epochs=args.epochs, 
            device=device,
            output_dir=output_dir
        )
        
        print(f"Training completed. Best validation loss: {best_val_loss:.4f}")
        print(f"Results and checkpoints saved to '{output_dir}'")
    except Exception as e:
        print(f"Error during training: {e}")
        # Try to save model even if training fails
        torch.save({
            'epoch': -1,
            'model_state_dict': model.state_dict(),
            'error': str(e)
        }, os.path.join(output_dir, 'error_checkpoint.pth'))
        print(f"Training failed, saved model state to 'error_checkpoint.pth'")

if __name__ == '__main__':
    main()
