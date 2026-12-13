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

