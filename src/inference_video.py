import os
import cv2
import torch
import numpy as np
from PIL import Image
from collections import deque
from torchvision import transforms

from config import PathConfig, TrainConfig, PreprocessConfig, InferenceConfig
from utils import MediaPipeFaceDetector, process_single_image
from models import EfficientNetB2SmileDetector

class TemporalSmoother:
    """
    Applies moving average temporal smoothing to prediction probabilities across consecutive frames.
    """
    def __init__(self, window_size=5):
        self.buffer = deque(maxlen=window_size)
    
    def update(self, val):
        self.buffer.append(val)
        return sum(self.buffer) / len(self.buffer)

class SmileVideoInference:
    """
    Main real-time inference class for webcam and video smile detection.
    """
    def __init__(self, model_path=PathConfig.BEST_MODEL_PATH):
        self.device = torch.device(TrainConfig.DEVICE)
        
        # Load pre-trained model
        self.model = EfficientNetB2SmileDetector(pretrained=False, freeze_backbone=False)
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"--> Loaded model weights successfully from: {model_path}")
        else:
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize detector and temporal smoothers
        self.face_detector = MediaPipeFaceDetector()
        self.smoothers = {} # Dictionary to store smoothers for active face slots

        self.transform = transforms.Compose([
            transforms.Resize(PreprocessConfig.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def preprocess_crop(self, face_crop_bgr):
            """
            Preprocesses a cropped face image to PyTorch tensor matching ImageNet normalization.
            """
            rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensor = self.transform(pil_img).unsqueeze(0)
            return tensor.to(self.device)
        
    