import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import transforms

# Import configurations from config.py
from config import PathConfig, TrainConfig, PreprocessConfig

def parse_labels_file():
    """
    Parses the Genki-4K labels.txt file.
    Each line structure: <label (0 or 1)> <yaw> <pitch> <roll>
    Line index i (1-based) corresponds to filename 'fileXXXX.jpg'.
    """
    labels_path = PathConfig.LABELS_FILE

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

            # Skip images where face detection failed during preprocessing
            if not os.path.exists(os.path.join(PathConfig.PROCESSED_DATASET_DIR, img_name)):
                continue
            
            # Extract facial pose angles (yaw, pitch, roll) if needed
            pose_angles = [float(val) for val in parts[1:]] if len(parts) > 1 else []
            
            samples.append({
                "image_name": img_name,
                "label": label,
                "pose": pose_angles
            })
            
    return samples

def get_dataset_splits(samples):
    """
    Splits samples into train, validation, and test sets using stratified sampling.
    """
    labels = [sample["label"] for sample in samples]
    
    # First split: Train vs (Validation + Test)
    val_test_ratio = TrainConfig.VAL_RATIO + TrainConfig.TEST_RATIO
    train_samples, val_test_samples = train_test_split(
        samples, test_size=val_test_ratio, random_state=TrainConfig.SEED, stratify=labels
    )
    
    # Second split: Validation vs Test
    val_test_labels = [sample["label"] for sample in val_test_samples]
    relative_test_ratio = TrainConfig.TEST_RATIO / val_test_ratio
    val_samples, test_samples = train_test_split(
        val_test_samples, test_size=relative_test_ratio, random_state=TrainConfig.SEED, stratify=val_test_labels
    )
    
    return train_samples, val_samples, test_samples

def get_transforms(is_train):
    """
    Defines image transformations and data augmentation pipelines. Normalizes images using standard ImageNet mean and std.
    """
    image_size = PreprocessConfig.IMAGE_SIZE
    
    if is_train:
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize( # Align input distribution with ImageNet pretrained weights and keep gradients/weight updates balanced
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

class GenkiDataset(Dataset):
    """
    Custom PyTorch Dataset class for the Genki-4K smile dataset.
    """
    def __init__(self, samples, data_dir, transform=None):
        """
        Args:
        samples (list): List of sample dictionaries containing image_name and label.
        data_dir (str): Path to the folder containing image files.
        transform (callable, optional): torchvision transforms to be applied.
        """
        self.samples = samples
        self.data_dir = data_dir
        self.transform = transform
        
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = os.path.join(self.data_dir, sample["image_name"])
        
        # Load image and convert to RGB
        image = Image.open(img_path).convert("RGB")
        label = torch.tensor(sample["label"], dtype=torch.float32)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def create_dataloaders():
    """
    Main function to parse labels, generate splits, and return PyTorch DataLoaders.
    """
    data_dir = PathConfig.PROCESSED_DATASET_DIR
    samples = parse_labels_file()
    train_samples, val_samples, test_samples = get_dataset_splits(samples)
    
    # Create Dataset instances
    train_dataset = GenkiDataset(train_samples, data_dir, transform=get_transforms(is_train=True))
    val_dataset = GenkiDataset(val_samples, data_dir, transform=get_transforms(is_train=False))
    test_dataset = GenkiDataset(test_samples, data_dir, transform=get_transforms(is_train=False))
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=TrainConfig.BATCH_SIZE,
        shuffle=True,
        num_workers=TrainConfig.NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=TrainConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=TrainConfig.NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=TrainConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=TrainConfig.NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, val_loader, test_loader