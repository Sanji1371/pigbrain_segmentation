import os
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm

def load_data(t1_folder, mask_folder):
    """Load T1 and mask images from the respective folders."""
    # Support both .nii and .nii.gz formats for T1 images
    t1_files = sorted([f for f in os.listdir(t1_folder) 
                     if f.endswith('.nii') or f.endswith('.nii.gz')])
    # Support both .nii and .nii.gz formats for masks
    mask_files = sorted([f for f in os.listdir(mask_folder) 
                        if f.endswith('.nii') or f.endswith('.nii.gz')])
    
    print("Found:")
    print(f"- {len(t1_files)} T1 images")
    print(f"- {len(mask_files)} mask images")
    
    # Create a mapping from T1 base filename to full path
    t1_map = {}
    for f in t1_files:
        # Extract base name without extension
        base = os.path.splitext(f)[0]
        if base.endswith('.nii'):  # Handle double extension (.nii.gz)
            base = os.path.splitext(base)[0]
        t1_map[base] = os.path.join(t1_folder, f)
    
    # Create a mapping from mask base filename to full path
    mask_map = {}
    for f in mask_files:
        # Extract base name without extension
        base = os.path.splitext(f)[0]
        if base.endswith('.nii'):  # Handle double extension (.nii.gz)
            base = os.path.splitext(base)[0]
        # Remove 'mask_' prefix if present
        if base.startswith('mask_'):
            base = base[5:]  # Remove 'mask_' prefix
        mask_map[base] = os.path.join(mask_folder, f)
    
    # Find common keys (filenames that exist in both T1 and mask directories)
    common_keys = sorted(set(t1_map.keys()) & set(mask_map.keys()))
    print(f"Found {len(common_keys)} matched T1-mask pairs")
    
    # Load the matched pairs
    print("Loading MRI data...")
    t1_volumes = []
    mask_volumes = []
    
    for key in tqdm(common_keys, desc="Loading volumes"):
        # Load T1 volume
        t1_path = t1_map[key]
        t1_nifti = nib.load(t1_path)
        t1_volume = t1_nifti.get_fdata()
        t1_volumes.append(t1_volume)
        
        # Load mask volume
        mask_path = mask_map[key]
        mask_nifti = nib.load(mask_path)
        mask_volume = mask_nifti.get_fdata()
        mask_volumes.append(mask_volume)
    
    print(f"\nSuccessfully loaded {len(t1_volumes)} image-mask pairs\n")
    return t1_volumes, mask_volumes

def process_slices(volumes, masks, slice_range=None, plane='axial'):
    """Process volumes into 2D slices and prepare for training.
    
    Args:
        volumes: List of 3D volumes
        masks: List of 3D mask volumes
        slice_range: Optional range of slices to extract
        plane: Extraction plane - 'axial', 'sagittal', or 'coronal'
    """
    print(f"Processing {plane} slices:")
    
    # Initialize lists to store slices
    image_slices = []
    mask_slices = []
    
    # Process each volume
    for volume, mask in tqdm(zip(volumes, masks), total=len(volumes)):
        # Get dimensions based on the plane
        if plane == 'sagittal':
            depth = volume.shape[0]  # For sagittal, depth is the first dimension
        elif plane == 'coronal':
            depth = volume.shape[1]  # For coronal, depth is the second dimension
        else:  # axial (default)
            depth = volume.shape[2]  # For axial, depth is the third dimension
        
        # Determine slice range
        if slice_range is None:
            start_slice = 0
            end_slice = depth
        else:
            start_slice = max(0, slice_range[0])
            end_slice = min(depth, slice_range[1])
        
        # Extract slices
        print(f"\nExtracting {plane} slices: ", end="")
        for z in tqdm(range(start_slice, end_slice)):
            # Extract slice based on plane
            if plane == 'sagittal':
                image_slice = volume[z, :, :].astype(np.float32)
                mask_slice = mask[z, :, :].astype(np.float32)
            elif plane == 'coronal':
                image_slice = volume[:, z, :].astype(np.float32)
                mask_slice = mask[:, z, :].astype(np.float32)
            else:  # axial (default)
                image_slice = volume[:, :, z].astype(np.float32)
                mask_slice = mask[:, :, z].astype(np.float32)
            
            # Skip slices with no mask content
            if np.sum(mask_slice) == 0:
                continue
            
            # Normalize image slice
            image_slice = (image_slice - np.min(image_slice)) / (np.max(image_slice) - np.min(image_slice) + 1e-8)
            
            # Convert mask to binary
            mask_slice = (mask_slice > 0).astype(np.float32)
            
            # Add channel dimension
            image_slice = np.expand_dims(image_slice, axis=0)
            mask_slice = np.expand_dims(mask_slice, axis=0)
            
            # Append to lists
            image_slices.append(image_slice)
            mask_slices.append(mask_slice)
            
            # Free up memory
            del image_slice
            del mask_slice
        
        # Free up memory
        del volume
        del mask
    
    # Convert to numpy arrays
    print("\nConverting to numpy arrays...")
    image_slices = np.array(image_slices, dtype=np.float32)  # Shape: (N, 1, H, W)
    mask_slices = np.array(mask_slices, dtype=np.float32)    # Shape: (N, 1, H, W)
    
    return image_slices, mask_slices

class BrainMRIDataset(Dataset):
    """PyTorch Dataset for Brain MRI data."""
    def __init__(self, images, masks, transform=None, augment=False):
        self.images = torch.FloatTensor(images)
        self.masks = torch.FloatTensor(masks)
        self.transform = transform
        self.augment = augment

    def __len__(self):
        return len(self.images)
    
    def apply_augmentation(self, image, mask):
        """Apply enhanced MRI-specific augmentation techniques."""
        # ----- SPATIAL TRANSFORMATIONS -----
        
        # Random rotation (±15 degrees)
        if torch.rand(1) > 0.5:
            angle = torch.randint(-15, 15, (1,)).item()
            image = transforms.functional.rotate(image, angle)
            mask = transforms.functional.rotate(mask, angle)
        
        # Random horizontal flip
        if torch.rand(1) > 0.5:
            image = transforms.functional.hflip(image)
            mask = transforms.functional.hflip(mask)
        
        # Random vertical flip
        if torch.rand(1) > 0.5:
            image = transforms.functional.vflip(image)
            mask = transforms.functional.vflip(mask)
            
        # Random scaling (0.9-1.1)
        if torch.rand(1) > 0.5:
            scale_factor = 0.9 + torch.rand(1).item() * 0.2  # Range [0.9, 1.1]
            orig_size = image.shape[-2:]
            
            # Resize both image and mask
            resized_size = [int(orig_size[0] * scale_factor), int(orig_size[1] * scale_factor)]
            
            image = transforms.functional.resize(image, resized_size, antialias=True)
            mask = transforms.functional.resize(mask, resized_size, antialias=True)
            
            # Crop or pad back to original size
            image = transforms.functional.center_crop(image, orig_size)
            mask = transforms.functional.center_crop(mask, orig_size)
            
        # Random shearing (±5 degrees)
        if torch.rand(1) > 0.7:  # Less frequent
            shear = (torch.rand(1).item() * 10 - 5)  # Range [-5, 5]
            
            # Apply affine transform
            height, width = image.shape[-2:]
            center = (width // 2, height // 2)
            
            # Create affine matrix for shearing
            affine_matrix = torch.tensor([
                [1, shear/50, 0],
                [0, 1, 0]
            ], dtype=torch.float)
            
            # Apply transform
            grid = torch.nn.functional.affine_grid(
                affine_matrix.unsqueeze(0), 
                size=(1, 1, height, width), 
                align_corners=False
            )
            
            image = torch.nn.functional.grid_sample(
                image.unsqueeze(0), grid, mode='bilinear', padding_mode='border', align_corners=False
            ).squeeze(0)
            
            mask = torch.nn.functional.grid_sample(
                mask.unsqueeze(0), grid, mode='nearest', padding_mode='border', align_corners=False
            ).squeeze(0)
        
        # ----- INTENSITY TRANSFORMATIONS -----
        
        # Random brightness adjustment (image only)
        if torch.rand(1) > 0.5:
            brightness_factor = torch.rand(1).item() * 0.4 + 0.8  # Range [0.8, 1.2]
            image = transforms.functional.adjust_brightness(image, brightness_factor)
        
        # Random contrast adjustment (image only)
        if torch.rand(1) > 0.5:
            contrast_factor = torch.rand(1).item() * 0.4 + 0.8  # Range [0.8, 1.2]
            image = transforms.functional.adjust_contrast(image, contrast_factor)
        
        # Random gamma adjustment (image only)
        if torch.rand(1) > 0.5:
            gamma = torch.rand(1).item() * 0.4 + 0.8  # Range [0.8, 1.2]
            image = transforms.functional.adjust_gamma(image, gamma)
            
        # Random Gaussian blur (simulate partial volume effect)
        if torch.rand(1) > 0.7:  # Less frequent
            sigma = torch.rand(1).item() * 0.8 + 0.2  # Range [0.2, 1.0]
            image = transforms.functional.gaussian_blur(image, kernel_size=3, sigma=sigma)
        
        # Random Gaussian noise (simulate MRI noise)
        if torch.rand(1) > 0.5:
            # For MRI, Rician noise is more accurate but Gaussian is a decent approximation
            noise_level = torch.rand(1).item() * 0.07  # Range [0, 0.07]
            noise = torch.randn_like(image) * noise_level
            image = image + noise
            image = torch.clamp(image, 0, 1)
            
        # MRI-specific bias field simulation
        if torch.rand(1) > 0.7:  # Less frequent
            # Create a simple bias field (smooth intensity variation)
            h, w = image.shape[-2:]
            y, x = torch.meshgrid(
                torch.linspace(-1, 1, h),
                torch.linspace(-1, 1, w),
                indexing='ij'
            )
            
            # Create a smooth polynomial bias field
            bias = 1.0 + 0.2 * (x**2 + y**2)  # Range [1.0, 1.2]
            bias = bias.to(image.device)
            
            # Apply bias field (multiplicative)
            image = image * bias
            image = torch.clamp(image, 0, 1)
        
        # Random elastic deformation (simulate anatomical variations)
        if torch.rand(1) > 0.5:
            sigma = torch.rand(1).item() * 3 + 2  # Range [2, 5]
            alpha = torch.rand(1).item() * 50 + 50  # Range [50, 100]
            
            # Generate random displacement fields
            dx = torch.randn_like(image) * alpha
            dy = torch.randn_like(image) * alpha
            
            # Apply Gaussian blur to displacement fields
            dx = transforms.functional.gaussian_blur(dx, kernel_size=7, sigma=sigma)
            dy = transforms.functional.gaussian_blur(dy, kernel_size=7, sigma=sigma)
            
            # Create meshgrid
            h, w = image.shape[-2:]
            x = torch.arange(w)
            y = torch.arange(h)
            x, y = torch.meshgrid(x, y, indexing='xy')
            
            # Add displacement
            x = x + dx[0]
            y = y + dy[0]
            
            # Normalize coordinates to [-1, 1]
            x = (x / (w - 1)) * 2 - 1
            y = (y / (h - 1)) * 2 - 1
            
            # Stack coordinates
            grid = torch.stack([x, y], dim=-1).unsqueeze(0)
            
            # Apply deformation
            image = torch.nn.functional.grid_sample(image.unsqueeze(0), grid, mode='bilinear', padding_mode='border', align_corners=False)[0]
            mask = torch.nn.functional.grid_sample(mask.unsqueeze(0), grid, mode='nearest', padding_mode='border', align_corners=False)[0]
        
        return image, mask

    def __getitem__(self, idx):
        image = self.images[idx]
        mask = self.masks[idx]
        
        if self.augment:
            image, mask = self.apply_augmentation(image, mask)
        
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
        
        return image, mask

def create_dataloaders(image_slices, mask_slices, batch_size=32, train_split=0.8, val_split=0.1):
    """Create train, validation, and test dataloaders."""
    # Calculate split indices
    n_samples = len(image_slices)
    train_size = int(train_split * n_samples)
    val_size = int(val_split * n_samples)
    test_size = n_samples - train_size - val_size
    
    # Split indices
    indices = np.random.permutation(n_samples)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    # Create datasets
    train_dataset = BrainMRIDataset(
        image_slices[train_indices],
        mask_slices[train_indices],
        augment=True
    )
    val_dataset = BrainMRIDataset(
        image_slices[val_indices],
        mask_slices[val_indices],
        augment=False
    )
    test_dataset = BrainMRIDataset(
        image_slices[test_indices],
        mask_slices[test_indices],
        augment=False
    )
    
    # Create dataloaders with memory-efficient settings
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader

# Example usage:
if __name__ == "__main__":
    # Load data
    t1_folder = "path/to/t1/folder"
    mask_folder = "path/to/mask/folder"
    
    # Load volumes
    image_volumes, mask_volumes = load_data(t1_folder, mask_folder)
    
    # Process into slices
    image_slices, mask_slices = process_slices(image_volumes, mask_volumes, plane='axial')
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        image_slices,
        mask_slices,
        batch_size=32
    )
    
    print(f"Number of training batches: {len(train_loader)}")
