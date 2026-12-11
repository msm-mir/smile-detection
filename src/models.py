import torch.nn as nn
from torchvision import models

class EfficientNetB2SmileDetector(nn.Module):
    """
    Smile detection model using EfficientNet-B2 architecture with Transfer Learning support.
    """
    def __init__(self, pretrained=True, freeze_backbone=True):
        super(EfficientNetB2SmileDetector, self).__init__()
        
        # Load pre-trained EfficientNet-B2 weights
        if pretrained:
            weights = models.EfficientNet_B2_Weights.IMAGENET1K_V1
            self.backbone = models.efficientnet_b2(weights=weights)
        else:
            self.backbone = models.efficientnet_b2(weights=None)
        
        # Freeze backbone parameters for initial feature extraction
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Get the input feature dimension of the default classifier
        in_features = self.backbone.classifier[1].in_features
        
        # Replace original classifier head with custom binary classification head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, 1) # Single output logit for binary classification 
        )
    
    def forward(self, x):
        """
        Forward pass through the network.
        Returns raw logit output (apply sigmoid for probability).
        """
        return self.backbone(x)

    def unfreeze_backbone(self, num_blocks=None):
        """
        Unfreezes backbone layers for fine-tuning.
        Args:
        num_blocks (int, optional): Number of last feature blocks to unfreeze. If None, unfreezes all layers.
        """
        if num_blocks is None:
            # Unfreeze all feature extractor layers
            for param in self.backbone.features.parameters():
                param.requires_grad = True
        else:
            # Unfreeze only the last N layers/blocks of the backbone
            for block in self.backbone.features[-num_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True