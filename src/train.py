import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_score, recall_score, f1_score

from config import PathConfig, TrainConfig
from dataset import create_dataloaders
from models import MobileNetV2SmileDetector

def set_seed():
    """
    Sets random seeds for reproducibility across runs.
    """
    seed = TrainConfig.SEED
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

