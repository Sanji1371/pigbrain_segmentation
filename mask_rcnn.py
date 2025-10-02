import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

def get_maskrcnn_model(num_classes, pretrained=True):
    """
    Get Mask R-CNN model with pretrained weights from MS COCO.
    Args:
        num_classes (int): Number of classes (including background)
        pretrained (bool): Whether to use pretrained weights
    """
    # Load pre-trained model
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn_v2(weights=weights)
    
    # Get number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    # Replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    # Get number of input features for mask predictor
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    
    # Replace the mask predictor with a new one
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes
    )
    
    return model

class MaskRCNNWrapper(torch.nn.Module):
    """
    Wrapper class for Mask R-CNN to make it compatible with the existing training pipeline.
    """
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.model = get_maskrcnn_model(num_classes, pretrained)
        
    def forward(self, images, targets=None):
        # If targets are provided (during training or validation with targets)
        if targets is not None:
            # In training mode, compute losses
            if self.training:
                loss_dict = self.model(images, targets)
                return loss_dict
            # In eval mode with targets, also compute losses for validation
            else:
                self.model.train()  # Temporarily set to train mode
                loss_dict = self.model(images, targets)
                self.model.eval()   # Set back to eval mode
                return loss_dict
        
        # During inference without targets, just return predictions
        return self.model(images)

    def train(self, mode=True):
        self.training = mode
        self.model.train(mode)
        return self