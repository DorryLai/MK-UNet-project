#!/usr/bin/env python
"""Train original MK-UNet on real ACDC 4-class segmentation (GPU, multi-class Dice loss)."""
import os, sys, time, logging, json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

##############################################################################
# 1. ACDC Multi-class Dataset
##############################################################################
class ACDCDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, mask_dir, img_size=224, augmentation=False):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.img_size = img_size
        self.augmentation = augmentation

        self.img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg'))])
        self.mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith(('.png', '.jpg'))])

        # Ensure pairing
        common = set(self.img_files) & set(self.mask_files)
        self.img_files = sorted([f for f in self.img_files if f in common])
        self.mask_files = sorted([f for f in self.mask_files if f in common])

        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        if augmentation:
            self.transform = A.Compose([
                A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.7, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=30, p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.Normalize(mean=mean, std=std),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(height=img_size, width=img_size),
                A.Normalize(mean=mean, std=std),
                ToTensorV2()
            ])

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_dir / self.img_files[idx]
        mask_path = self.mask_dir / self.mask_files[idx]

        image = np.array(Image.open(img_path).convert("RGB"))  # H,W,3
        mask = np.array(Image.open(mask_path).convert("L"))     # H,W, 0-3

        augmented = self.transform(image=image, mask=mask)
        image = augmented['image']      # C,H,W, float32
        mask = augmented['mask'].long() # H,W, int64

        return image, mask


##############################################################################
# 2. Multi-class Dice Loss
##############################################################################
class MultiClassDiceLoss(nn.Module):
    def __init__(self, num_classes=4, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred, target):
        # pred: B,C,H,W logits ; target: B,H,W long
        pred = F.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()  # B,C,H,W

        dice = 0.0
        for c in range(1, self.num_classes):  # skip background class 0
            pred_c = pred[:, c, :, :]
            target_c = target_one_hot[:, c, :, :]
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            dice += (2. * intersection + self.smooth) / (union + self.smooth)

        return 1 - dice / (self.num_classes - 1)


class CombinedLoss(nn.Module):
    def __init__(self, num_classes=4, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = MultiClassDiceLoss(num_classes=num_classes)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        return self.ce_weight * self.ce(pred, target) + self.dice_weight * self.dice(pred, target)


##############################################################################
# 3. Metrics (per-class Dice + IoU)
##############################################################################
def compute_metrics(pred_logits, target, num_classes=4):
    """pred_logits: B,C,H,W ; target: B,H,W long"""
    pred = pred_logits.argmax(dim=1)  # B,H,W
    dices = []
    ious = []
    for c in range(1, num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        dc = (2. * intersection) / (pred_c.sum() + target_c.sum() + 1e-8)
        union = pred_c.sum() + target_c.sum() - intersection
        iou_c = intersection / (union + 1e-8)
        dices.append(dc.item())
        ious.append(iou_c.item())
    return np.mean(dices), np.mean(ious)


##############################################################################
# 4. Training
##############################################################################
def main():
    # --- Config ---
    DATA_ROOT = "E:/MK-UNet-CourseProject/dataset_acdc"
    SAVE_DIR = "E:/MK-UNet-CourseProject/original_result_real"
    IMG_SIZE = 224
    BATCH_SIZE = 8
    EPOCHS = 20
    LR = 1e-4
    NUM_CLASSES = 4
    NUM_WORKERS = 0  # Windows multiprocessing safe

    os.makedirs(SAVE_DIR, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Using device] {device}")

    # --- Data ---
    train_img_dir = os.path.join(DATA_ROOT, "train", "images")
    train_mask_dir = os.path.join(DATA_ROOT, "train", "masks")
    val_img_dir = os.path.join(DATA_ROOT, "val", "images")
    val_mask_dir = os.path.join(DATA_ROOT, "val", "masks")

    train_dataset = ACDCDataset(train_img_dir, train_mask_dir, img_size=IMG_SIZE, augmentation=True)
    val_dataset = ACDCDataset(val_img_dir, val_mask_dir, img_size=IMG_SIZE, augmentation=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    print(f"Train: {len(train_dataset)} slices | Val: {len(val_dataset)} slices | Batch: {BATCH_SIZE}")

    # --- Model ---
    from mkunet_network import MK_UNet
    model = MK_UNet(num_classes=NUM_CLASSES, input_channels=3, deep_supervision=False).to(device)

    # Count params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {total_params:,} total / {trainable_params:,} trainable")

    # --- Loss, Optimizer, Scheduler ---
    criterion = CombinedLoss(num_classes=NUM_CLASSES, ce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # --- Logging ---
    log_file = os.path.join(SAVE_DIR, "training_log.csv")
    with open(log_file, 'w') as f:
        f.write("epoch,train_loss,val_loss,val_dice_mean,val_iou_mean,lr\n")

    best_dice = 0.0
    best_epoch = 0
    metrics_history = []

    print("\n========== Starting Training ==========")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{EPOCHS}")
        for images, masks in pbar:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            if isinstance(outputs, list):
                outputs = outputs[0]
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss /= len(train_loader)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        val_dice_list, val_iou_list = [], []
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                if isinstance(outputs, list):
                    outputs = outputs[0]
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                dm, im = compute_metrics(outputs, masks, NUM_CLASSES)
                val_dice_list.append(dm)
                val_iou_list.append(im)

        val_loss /= len(val_loader)
        val_dice_mean = np.mean(val_dice_list)
        val_iou_mean = np.mean(val_iou_list)

        print(f"Epoch {epoch:3d} | TrainLoss {train_loss:.4f} | ValLoss {val_loss:.4f} | "
              f"ValDice {val_dice_mean:.4f} | ValIoU {val_iou_mean:.4f} | LR {current_lr:.2e}")

        with open(log_file, 'a') as f:
            f.write(f"{epoch},{train_loss:.6f},{val_loss:.6f},{val_dice_mean:.6f},{val_iou_mean:.6f},{current_lr:.8f}\n")

        metrics_history.append({
            'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
            'val_dice': val_dice_mean, 'val_iou': val_iou_mean
        })

        # Save best
        if val_dice_mean > best_dice:
            best_dice = val_dice_mean
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_dice': best_dice,
                'val_iou': val_iou_mean,
            }, os.path.join(SAVE_DIR, "best_model.pth"))
            print(f"  >>> Best model saved! Dice={best_dice:.4f}")

    # --- Final Evaluation on Test Set ---
    print("\n========== Test Evaluation ==========")
    test_img_dir = os.path.join(DATA_ROOT, "test", "images")
    test_mask_dir = os.path.join(DATA_ROOT, "test", "masks")
    test_dataset = ACDCDataset(test_img_dir, test_mask_dir, img_size=IMG_SIZE, augmentation=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # Load best model
    checkpoint = torch.load(os.path.join(SAVE_DIR, "best_model.pth"), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    test_dice_list, test_iou_list = [], []
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Testing"):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            if isinstance(outputs, list):
                outputs = outputs[0]
            dm, im = compute_metrics(outputs, masks, NUM_CLASSES)
            test_dice_list.append(dm)
            test_iou_list.append(im)

    test_dice = np.mean(test_dice_list)
    test_iou = np.mean(test_iou_list)
    print(f"\nFinal Test Results: Dice={test_dice:.4f}, IoU={test_iou:.4f}")

    # Save final metrics
    final_metrics = {
        'train_slices': len(train_dataset),
        'val_slices': len(val_dataset),
        'test_slices': len(test_dataset),
        'best_epoch': best_epoch,
        'best_val_dice': float(best_dice),
        'test_dice': float(test_dice),
        'test_iou': float(test_iou),
        'best_val_iou': float(metrics_history[best_epoch - 1]['val_iou']),
        'dataset': 'ACDC (real)'
    }

    with open(os.path.join(SAVE_DIR, "metrics.txt"), 'w') as f:
        json.dump(final_metrics, f, indent=2)

    print(f"\nMetrics saved to {SAVE_DIR}/metrics.txt")
    print(f"Training log saved to {SAVE_DIR}/training_log.csv")
    print("========== Done! ==========\n")


if __name__ == "__main__":
    main()