import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import transforms

# Import configurations from config.py
from config import PathConfig, TrainConfig, PreprocessConfig

def parse_labels_file(labels_path):
    """
    Parses the Genki-4K labels.txt file.
    Each line structure: <label (0 or 1)> <yaw> <pitch> <roll>
    Line index i (1-based) corresponds to filename 'fileXXXX.jpg'.
    """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels file not found at: {labels_path}")

    samples = []
    with open(labels_path, "r") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            label = int(parts[0])
            
            # Format filename as file0001.jpg, file0002.jpg, etc.
            img_name = f"file{idx:04d}.jpg"
            
            # Extract facial pose angles (yaw, pitch, roll) if needed
            pose_angles = [float(val) for val in parts[1:]] if len(parts) > 1 else []
            
            samples.append({
                "image_name": img_name,
                "label": label,
                "pose": pose_angles
            })
            
    return samples