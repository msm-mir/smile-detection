import os
import torch

class PathConfig:
    """Project Paths & Directories"""
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # dataset and labels path
    DATASET_DIR = os.path.join(BASE_DIR, "data", "files")
    LABELS_FILE = os.path.join(BASE_DIR, "labels.txt")
    
    # folder for cropped and aligned faces
    PROCESSED_DATASET_DIR = os.path.join(BASE_DIR, "data", "processed_faces")
    
    # folder for final weights of the model
    WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
    BEST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "best_model.pth")
    
    @classmethod
    def create_dirs(cls):
        os.makedirs(cls.PROCESSED_DATA_DIR, exist_ok=True)
        os.makedirs(cls.WEIGHTS_DIR, exist_ok=True)
        
class PreprocessConfig:
    """Face Detection, Alignment, and padding"""
    DETECTOR_TYPE = "retinaface"
    MARGIN_PERCENT = 0.15
    ALIGN_FACES = True
    IMAGE_SIZE = (224, 224)
    
