import torch.nn as nn
from torchvision import models

class MobileNetV2SmileDetector(nn.Module):
    """
    Smile detection model using MobileNetV2 architecture with Transfer Learning support.
    """
    def __init__(self, pretrained=True, freeze_backbone=True):
        super(MobileNetV2SmileDetector, self).__init__()
        
        # Load pre-trained MobileNetV2 weights
        if pretrained:
            weights = models.MobileNetV2_Weights.DEFAULT
            self.backbone = models.mobilenet_v2(weights=weights)
        else:
            self.backbone = models.mobilenet_v2(weights=None)
        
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

    