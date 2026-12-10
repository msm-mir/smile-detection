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

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """
    Trains the model for a single epoch.
    Returns:
    tuple: (average_loss, accuracy)
    """
    model.train() # Activate Dropout & BatchNorm updates the mean and variance of the batches
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    for images, labels in dataloader: # On each batch
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1) # Reshape label to (batch_size, 1) and match with dimensions of outputs
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward() # Backpropagation
        optimizer.step() # Update weights
        
        # Track running loss and predictions
        running_loss += loss.item() * images.size(0) # loss.item() is avg loss of this batch
        probabilities = torch.sigmoid(outputs)
        preds = (probabilities >= 0.5).float() # 1.0 smiling | 0.0 not smiling
        correct_predictions += torch.sum(preds == labels).item()
        total_samples += images.size(0)
        
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    return epoch_loss, epoch_acc

def evaluate(model, dataloader, criterion, device):
    """
    Evaluates the model on validation or test set.
    Returns:
    tuple: (loss, accuracy, precision, recall, f1)
    """
    model.eval() # Disable Dropout & 
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            probabilities = torch.sigmoid(outputs)
            preds = (probabilities >= 0.5).float()
            correct_predictions += torch.sum(preds == labels).item()
            total_samples += images.size(0)
            
            all_preds.extend(preds.cpu().numpy().flatten())
            all_targets.extend(labels.cpu().numpy().flatten())
    
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    
    # Calculate detailed evaluation metrics
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    
    return epoch_loss, epoch_acc, prec, rec, f1

