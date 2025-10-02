#!/usr/bin/env python3
"""
Utilities for Mask R-CNN brain segmentation.
This file contains helper functions used across training and testing.
"""

import torch

def move_target_to_device(target, device):
    """
    Move a target dictionary to the specified device.
    
    Args:
        target: Dictionary with keys: boxes, labels, masks, image_id
        device: Device to move tensors to
        
    Returns:
        target: Dictionary with all tensors moved to device
    """
    return {
        'boxes': target['boxes'].to(device),
        'labels': target['labels'].to(device),
        'masks': target['masks'].to(device),
        'image_id': target['image_id'].to(device)
    }

def get_bounding_box(mask):
    """
    Calculate bounding box coordinates for a binary mask.
    
    Args:
        mask: Binary mask tensor
        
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
        half_size = 10 // 2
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
    
    # Ensure minimum size and positive height/width
    min_size = 10
    if ymax - ymin < min_size:
        center = (ymax + ymin) // 2
        ymin = center - min_size // 2
        ymax = center + min_size // 2
        
    if xmax - xmin < min_size:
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

def prepare_maskrcnn_target(image, mask, device=None):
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
    
    # Get bounding box from mask
    bbox = get_bounding_box(mask)
    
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
