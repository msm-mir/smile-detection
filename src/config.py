import os
import torch

class PathConfig:
    """Project Paths & Directories"""
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # dataset and labels path
    DATASET_DIR = os.path.join(BASE_DIR, "data", "files")
    LABELS_FILE = os.path.join(BASE_DIR, "data", "labels.txt")
    
    # folder for cropped and aligned faces
    PROCESSED_DATASET_DIR = os.path.join(BASE_DIR, "data", "processed_faces")
    
    # folder for final weights of the model
    WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
    BEST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "best_model.pth")
    
    @classmethod
    def create_dirs(cls):
        os.makedirs(cls.PROCESSED_DATASET_DIR, exist_ok=True)
        os.makedirs(cls.WEIGHTS_DIR, exist_ok=True)
        
class PreprocessConfig:
    """Face Detection, Alignment, and padding"""
    DETECTOR_TYPE = "retinaface"
    MARGIN_PERCENT = 0.15
    ALIGN_FACES = True
    IMAGE_SIZE = (224, 224)
    
class TrainConfig:
    """Training Hyperparameters & Fine-Tuning"""
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # dataset splitting
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # training hyperparameters
    BATCH_SIZE = 32
    NUM_WORKERS = 2
    
    # phase 1: trin classification head with frozen backbone
    EPOCHS_HEAD = 5
    LR_HEAD = 1e-3
    
    # phase 2: unfreeze backbone and fine-tune the network
    EPOCHS_FINE_TUNE = 15
    LR_BACKBONE = 1e-5

    WEIGHT_DECAY = 1e-4
    
class InferenceConfig:
    """Inference Config and Bonus Parts"""
    SMILE_THRESHOLD = 0.50
    SMOOTHING_WINDOW_SIZE = 7 # temporal smoothing
    
    # visualization options
    SHOW_INTENSITY_BAR = True
    DRAW_STICKER = True
    MULTI_FACE = True