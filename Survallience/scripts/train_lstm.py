"""
Advanced CNN-LSTM Training Script (v2)
=====================================
Dataset        : CCTV-fight-detection-dataset-master
Optimization   : Data Amplification + Hard Augmentation + Cosine Scheduling

Improvements:
1. Data Amplification: Each video is treated as multiple random clips during training.
2. Hard Augmentation: Random Grayscale, Gaussian Blur, and stronger color jitter.
3. LR Scheduler: Switched to OneCycleLR for faster, more stable convergence.
4. Model v2: Uses the new 2-layer LSTM from core.models.
"""

import os
import sys
import time
import math
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T

# ── Ensure project root is on sys.path ────────────────────────────────────────
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.models import CNNLSTM

# ══════════════════════════════════════════════════════════════════════════════
# Hyperparameters
# ══════════════════════════════════════════════════════════════════════════════
CFG = {
    "dataset_root"     : os.path.join("Data", "CCTV-fight-detection-dataset-master"),
    "seq_length"       : 16,       
    "img_size"         : 112,      
    "val_split"        : 0.20,     # Larger val split for better verification
    
    "batch_size"       : 6,        
    "grad_accum_steps" : 4,
    "num_workers"      : 0,        # Keep 0 for Windows stability
    
    "epochs"           : 30,
    "max_lr"           : 5e-4,     # Peak LR for OneCycle
    "weight_decay"     : 5e-4,
    "label_smoothing"  : 0.1,

    "save_dir"         : "models",
    "model_name"       : "cnn_lstm_v2.pth",
    "best_name"        : "cnn_lstm_v2_best.pth",
}

# ══════════════════════════════════════════════════════════════════════════════
# Data Augmentation (Vastly Improved)
# ══════════════════════════════════════════════════════════════════════════════
TRAIN_TRANSFORMS = T.Compose([
    T.ToPILImage(),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    T.RandomGrayscale(p=0.2),
    T.RandomApply([T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0))], p=0.3),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = T.Compose([
    T.ToPILImage(),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ══════════════════════════════════════════════════════════════════════════════
# Video Utilities
# ══════════════════════════════════════════════════════════════════════════════
def load_video_frames(video_path, seq_length, img_size, transform=None, is_train=True):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < seq_length:
        indices = sorted(random.choices(range(max(1, total_frames)), k=seq_length))
    else:
        if is_train:
            # Random starting point for data amplification
            start = random.randint(0, total_frames - seq_length)
            indices = list(range(start, start + seq_length))
        else:
            # Center clip for validation
            start = (total_frames - seq_length) // 2
            indices = list(range(start, start + seq_length))

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (img_size, img_size))
        
        if transform:
            frames.append(transform(frame))
        else:
            frames.append(torch.from_numpy(frame.transpose(2, 0, 1)).float() / 255.0)
            
    cap.release()
    return torch.stack(frames)

# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════
class FightDataset(Dataset):
    def __init__(self, dataset_root, seq_length, img_size, transform=None, samples_per_video=3):
        self.seq_length = seq_length
        self.img_size = img_size
        self.transform = transform
        self.samples_per_video = samples_per_video # Amplification factor
        self.videos = []
        
        class_map = {"fight": 1, "noFight": 0}
        for cls_name, label in class_map.items():
            cls_dir = os.path.join(dataset_root, cls_name)
            if not os.path.isdir(cls_dir): continue
            for v in os.listdir(cls_dir):
                if v.lower().endswith((".mp4", ".avi")):
                    self.videos.append((os.path.join(cls_dir, v), label))
        
        print(f"[Dataset] Found {len(self.videos)} source videos.")

    def __len__(self):
        return len(self.videos) * self.samples_per_video

    def __getitem__(self, idx):
        video_idx = idx // self.samples_per_video
        video_path, label = self.videos[video_idx]
        
        # is_train is True if we are inside the training set, handled by indices usually
        # but here we just sample randomly every time __getitem__ is called during training
        tensor = load_video_frames(video_path, self.seq_length, self.img_size, self.transform, is_train=True)
        
        if tensor is None:
            tensor = torch.zeros(self.seq_length, 3, self.img_size, self.img_size)
        return tensor, torch.tensor(label, dtype=torch.long)

# ══════════════════════════════════════════════════════════════════════════════
# Training Helpers
# ══════════════════════════════════════════════════════════════════════════════
def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, accum_steps):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for step, (frames, labels) in enumerate(loader, 1):
        frames, labels = frames.to(device), labels.to(device)

        with autocast("cuda", enabled=device.type == "cuda"):
            outputs = model(frames)
            loss = criterion(outputs, labels) / accum_steps

        scaler.scale(loss).backward()

        if step % accum_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step() # Step scheduler every batch for OneCycle

        total_loss += loss.item() * accum_steps
    return total_loss / len(loader)

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for frames, labels in loader:
        frames, labels = frames.to(device), labels.to(device)
        with autocast("cuda", enabled=device.type == "cuda"):
            outputs = model(frames)
            loss = criterion(outputs, labels)
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total if total > 0 else 0

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Training on: {device}")

    # Build Loaders
    full_ds = FightDataset(CFG["dataset_root"], CFG["seq_length"], CFG["img_size"], transform=TRAIN_TRANSFORMS)
    n_val = int(len(full_ds) * CFG["val_split"])
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    val_ds.dataset.transform = VAL_TRANSFORMS
    
    loader_kwargs = dict(batch_size=CFG["batch_size"], num_workers=CFG["num_workers"], pin_memory=True, drop_last=True)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    # Model, Optimizer, Scaler
    model = CNNLSTM(num_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["max_lr"], weight_decay=CFG["weight_decay"])
    
    # OneCycleLR Scheduler
    total_steps = len(train_loader) * CFG["epochs"] // CFG["grad_accum_steps"]
    scheduler = OneCycleLR(optimizer, max_lr=CFG["max_lr"], total_steps=total_steps, pct_start=0.3)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val_acc = 0.0
    os.makedirs(CFG["save_dir"], exist_ok=True)

    print(f"\n[Train] Starting {CFG['epochs']} epochs. Effective Batches: {len(train_loader)//CFG['grad_accum_steps']}\n")

    for epoch in range(1, CFG["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, CFG["grad_accum_steps"])
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        elapsed = time.time() - t0
        print(f"Epoch {epoch:>2} | Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Time: {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CFG["save_dir"], CFG["best_name"]))
            print(f"  --> Saved Best Model ({val_acc*100:.2f}%)")

    torch.save(model.state_dict(), os.path.join(CFG["save_dir"], CFG["model_name"]))
    print(f"\n[Done] Model saved to {CFG['save_dir']}")

if __name__ == "__main__":
    train()
