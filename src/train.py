import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_score, recall_score, f1_score

from config import PathConfig, TrainConfig, InferenceConfig
from dataset import create_dataloaders
from models import EfficientNetB2SmileDetector

def set_seed():
    """
    Sets random seeds for reproducibility across runs.
    """
    seed = TrainConfig.SEED
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def train_one_epoch(model, dataloader, criterion, optimizer, device, threshold):
    """
    Trains the model for a single epoch.
    Returns:
    tuple: (average_loss, accuracy)
    """
    model.train() # Activate Dropout & BatchNorm updates the mean and variance of the batches
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    # Keep frozen backbone BatchNorm layers in evaluation mode
    if not any(p.requires_grad for p in model.backbone.features.parameters()):
        model.backbone.features.eval()
    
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
        preds = (probabilities >= threshold).float() # 1.0 smiling | 0.0 not smiling
        correct_predictions += torch.sum(preds == labels).item()
        total_samples += images.size(0)
        
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    return epoch_loss, epoch_acc

def evaluate(model, dataloader, criterion, device, threshold):
    """
    Evaluates the model on validation or test set.
    Returns:
    tuple: (loss, accuracy, precision, recall, f1)
    """
    model.eval() # Disable Dropout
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
            preds = (probabilities >= threshold).float()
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

def run_training():
    """
    Main training execution function containing two-phase training & final testing.
    """
    set_seed()
    PathConfig.create_dirs()
    
    device = torch.device(TrainConfig.DEVICE)
    print(f"--> Using device: {device}")
    
    # 1. Create DataLoaders
    print("--> Loading dataset splits...")
    train_loader, val_loader, test_loader = create_dataloaders()
    
    # 2. Initialize Model and Loss Function
    model = EfficientNetB2SmileDetector(pretrained=True, freeze_backbone=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    
    best_val_acc = 0.0
    threshold = InferenceConfig.SMILE_THRESHOLD
    
    # ==========================================
    # PHASE 1: Train Classification Head Only
    # ==========================================
    print("\n" + "="*50)
    print("Phase 1: Training Classification Head (Backbone Frozen)")
    print("="*50)
    
    optimizer_head = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=TrainConfig.LR_HEAD,
        weight_decay=TrainConfig.WEIGHT_DECAY
    )
    
    for epoch in range(1, TrainConfig.EPOCHS_HEAD + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer_head, device, threshold)
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, criterion, device, threshold)
        elapsed = time.time() - t0
        
        print(f"Epoch [{epoch}/{TrainConfig.EPOCHS_HEAD}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} - Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} - Acc: {val_acc*100:.2f}% - Prec: {val_prec:.4f} - Rec: {val_rec:.4f} - F1: {val_f1:.4f}")
            
    # ==========================================
    # PHASE 2: Fine-Tuning (Unfreeze Backbone)
    # ==========================================
    print("\n" + "="*50)
    print("Phase 2: Fine-Tuning Entire Backbone")
    print("="*50)

    # Unfreeze only the last N blocks instead of full backbone
    model.unfreeze_backbone(num_blocks=None)
    optimizer_fine = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=TrainConfig.LR_BACKBONE,
        weight_decay=TrainConfig.WEIGHT_DECAY
    )

    # Cosine decay: large steps early, small steps to settle at the end
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_fine, T_max=TrainConfig.EPOCHS_FINE_TUNE)
    
    for epoch in range(1, TrainConfig.EPOCHS_FINE_TUNE + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer_fine, device, threshold)
        scheduler.step()
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, criterion, device, threshold)
        elapsed = time.time() - t0
        
        print(f"Fine-Tune Epoch [{epoch}/{TrainConfig.EPOCHS_FINE_TUNE}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} - Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} - Acc: {val_acc*100:.2f}% - Prec: {val_prec:.4f} - Rec: {val_rec:.4f} - F1: {val_f1:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), PathConfig.BEST_MODEL_PATH)
            print(f"    >>> Model Checkpoint Saved! (Best Val Acc: {best_val_acc*100:.2f}%)")
    
    # ==========================================
    # FINAL EVALUATION ON UNSEEN TEST SET
    # ==========================================
    print("\n" + "="*50)
    print("Final Evaluation on Test Set")
    print("="*50)
    
    # Load best trained model weights
    if os.path.exists(PathConfig.BEST_MODEL_PATH):
        model.load_state_dict(torch.load(PathConfig.BEST_MODEL_PATH, map_location=device))
        print(f"--> Loaded best model weights from {PathConfig.BEST_MODEL_PATH}")
        
    test_loss, test_acc, test_prec, test_rec, test_f1 = evaluate(model, test_loader, criterion, device, threshold)
    
    print("\n" + "*"*40)
    print(f" FINAL TEST LOSS : {test_loss:.4f}")
    print(f" FINAL TEST ACCURACY : {test_acc * 100:.2f}%")
    print(f" FINAL TEST PRECISION: {test_prec:.4f}")
    print(f" FINAL TEST RECALL : {test_rec:.4f}")
    print(f" FINAL TEST F1-SCORE : {test_f1:.4f}")
    print("*"*40 + "\n")
    
if __name__ == "__main__":
    run_training()