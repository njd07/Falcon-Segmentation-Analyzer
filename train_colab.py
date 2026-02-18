"""
=============================================================================
 TRAIN_COLAB.PY — Desert Semantic Segmentation (HackU Competition)
=============================================================================
 HOW TO USE:
   1. Open Google Colab → Runtime → Change runtime type → GPU (T4 is fine)
   2. Copy-paste this ENTIRE file into a single Colab cell
   3. Upload your dataset to Colab:
      - ZIP your /dataset/ folder
      - Upload to Colab, then unzip:
        !unzip dataset.zip -d /content/
      - OR mount Google Drive if dataset is there
   4. Update TRAIN_DIR, VAL_DIR, TEST_DIR paths below to match your setup
   5. Run the cell
   6. When done, download:
      - segmentation_head.pth  (model weights — ~800KB)
      - train_stats/           (plots + metrics)
      - predictions/           (test predictions for submission)

 MODEL: DINOv2 ViT-S/14 (frozen) + ConvNeXt Segmentation Head (trained)
 LOSS:  CrossEntropy + Dice (combined)
 METRIC: Mean IoU

 ⚠️  The SegmentationHeadConvNeXt class here MUST match inference/model.py
     DO NOT change the architecture without updating model.py too!
=============================================================================
"""

# ============================================================================
# IMPORTS
# ============================================================================
import os
import random
import numpy as np
from PIL import Image
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2

# ============================================================================
# CONFIG — CHANGE THESE PATHS TO MATCH YOUR COLAB SETUP
# ============================================================================

# --- Dataset Paths ---
# These match the unzipped structure in Colab
TRAIN_DIR = "/content/Offroad_Segmentation_Training_Dataset/train"
VAL_DIR   = "/content/Offroad_Segmentation_Training_Dataset/val"
TEST_DIR  = "/content/Offroad_Segmentation_testImages"

# --- Hyperparameters ---
BATCH_SIZE    = 4        # 4 for T4 GPU, try 8 if you have A100
N_EPOCHS      = 30       # more epochs = better IoU
LEARNING_RATE = 1e-4     # Adam learning rate
WEIGHT_DECAY  = 1e-5     # L2 regularization
SEED          = 42       # reproducibility

# --- Image Dimensions (MUST match official scripts) ---
# These are derived from: ((960/2) // 14) * 14 and ((540/2) // 14) * 14
IMG_W = int(((960 / 2) // 14) * 14)  # = 476
IMG_H = int(((540 / 2) // 14) * 14)  # = 266
TOKEN_W = IMG_W // 14  # = 34 (number of horizontal patches)
TOKEN_H = IMG_H // 14  # = 19 (number of vertical patches)

# --- DINOv2 Config ---
BACKBONE_SIZE = "small"   # "small" = ViT-S/14, matches official scripts
BACKBONE_ARCHS = {
    "small": "vits14",
    "base": "vitb14_reg",
    "large": "vitl14_reg",
    "giant": "vitg14_reg",
}

# --- Number of classes ---
N_CLASSES = 10  # Background + 9 object classes

# ============================================================================
# MASK CONVERSION — raw pixel values → class IDs
# ============================================================================
# Masks are single-channel PNGs with raw values like 0, 100, 200, etc.
# We remap them to sequential class IDs 0-9 for training.

value_map = {
    0:     0,   # Background
    100:   1,   # Trees
    200:   2,   # Lush Bushes
    300:   3,   # Dry Grass
    500:   4,   # Dry Bushes
    550:   5,   # Ground Clutter
    700:   6,   # Logs
    800:   7,   # Rocks
    7100:  8,   # Landscape
    10000: 9,   # Sky
}

# Class names for logging
CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky"
]

# Color palette for visualization (RGB)
COLOR_PALETTE = np.array([
    [0, 0, 0],        # Background - black
    [34, 139, 34],    # Trees - forest green
    [0, 255, 0],      # Lush Bushes - lime
    [210, 180, 140],  # Dry Grass - tan
    [139, 90, 43],    # Dry Bushes - brown
    [128, 128, 0],    # Ground Clutter - olive
    [139, 69, 19],    # Logs - saddle brown
    [128, 128, 128],  # Rocks - gray
    [160, 82, 45],    # Landscape - sienna
    [135, 206, 235],  # Sky - sky blue
], dtype=np.uint8)


def convert_mask(mask):
    """Convert raw mask pixel values to class IDs (0-9)."""
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, class_id in value_map.items():
        new_arr[arr == raw_value] = class_id
    return Image.fromarray(new_arr)


def mask_to_color(mask):
    """Convert a class mask (H, W) to colored RGB image (H, W, 3)."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(N_CLASSES):
        color_mask[mask == class_id] = COLOR_PALETTE[class_id]
    return color_mask


# ============================================================================
# DATASET
# ============================================================================

class MaskDataset(Dataset):
    """
    Loads image + mask pairs from Color_Images/ and Segmentation/ folders.
    Both share the same filenames (e.g., 0000060.png).
    """

    def __init__(self, data_dir, transform=None, mask_transform=None, augment=False):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.transform = transform
        self.mask_transform = mask_transform
        self.augment = augment
        self.data_ids = sorted(os.listdir(self.image_dir))

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        data_id = self.data_ids[idx]

        # Load image (RGB) and mask (single-channel)
        img_path = os.path.join(self.image_dir, data_id)
        mask_path = os.path.join(self.masks_dir, data_id)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)
        mask = convert_mask(mask)  # raw values → class IDs 0-9

        # Data augmentation: random horizontal flip (same for both)
        if self.augment and random.random() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        # Apply transforms
        if self.transform:
            image = self.transform(image)
            mask = self.mask_transform(mask) * 255  # rescale back to 0-9

        return image, mask


# ============================================================================
# MODEL: Segmentation Head (ConvNeXt-style)
# ============================================================================
# ⚠️ THIS MUST MATCH inference/model.py EXACTLY
# ============================================================================

class SegmentationHeadConvNeXt(nn.Module):
    """
    ConvNeXt-style segmentation head.
    Takes DINOv2 patch tokens and produces per-pixel class predictions.

    Input:  (B, N, C)     — N = H*W patch tokens, C = embedding dim (384 for ViT-S)
    Output: (B, classes, H, W) — per-pixel logits at patch resolution
    """

    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        # Stem: reduce channel dimension
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, padding=3),
            nn.GELU()
        )

        # ConvNeXt-style block: depthwise + pointwise
        self.block = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.GELU(),
        )

        # Final classifier: 128 → num_classes
        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        # Reshape tokens back to spatial grid
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.classifier(x)


# ============================================================================
# LOSS FUNCTION — CrossEntropy + Dice (combined)
# ============================================================================

class CombinedLoss(nn.Module):
    """
    CrossEntropy handles overall pixel classification.
    Dice handles class imbalance (boosts rare classes like Flowers, Logs).
    Total = CE + dice_weight * DiceLoss
    """

    def __init__(self, num_classes=10, dice_weight=1.0):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.num_classes = num_classes
        self.dice_weight = dice_weight

    def dice_loss(self, pred, target):
        pred_soft = F.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target, self.num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()

        smooth = 1e-5
        intersection = (pred_soft * target_one_hot).sum(dim=(2, 3))
        union = pred_soft.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        dice_per_class = (2.0 * intersection + smooth) / (union + smooth)

        return 1.0 - dice_per_class.mean()

    def forward(self, pred, target):
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        return ce + self.dice_weight * dice


# ============================================================================
# METRICS
# ============================================================================

def compute_iou(pred, target, num_classes=10):
    """Compute per-class IoU and return mean IoU + per-class list."""
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)

    iou_per_class = []
    for cls in range(num_classes):
        pred_mask = (pred == cls)
        target_mask = (target == cls)
        intersection = (pred_mask & target_mask).sum().float()
        union = (pred_mask | target_mask).sum().float()

        if union == 0:
            iou_per_class.append(float('nan'))
        else:
            iou_per_class.append((intersection / union).cpu().item())

    mean_iou = np.nanmean(iou_per_class)
    return mean_iou, iou_per_class


def compute_dice(pred, target, num_classes=10, smooth=1e-6):
    """Compute per-class Dice score and return mean."""
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)

    dice_per_class = []
    for cls in range(num_classes):
        pred_mask = (pred == cls)
        target_mask = (target == cls)
        intersection = (pred_mask & target_mask).sum().float()
        dice = (2.0 * intersection + smooth) / (pred_mask.sum().float() + target_mask.sum().float() + smooth)
        dice_per_class.append(dice.cpu().item())

    return np.mean(dice_per_class), dice_per_class


def compute_pixel_accuracy(pred, target):
    """Compute overall pixel accuracy."""
    pred_classes = torch.argmax(pred, dim=1)
    return (pred_classes == target).float().mean().cpu().item()


# ============================================================================
# EVALUATION FUNCTION
# ============================================================================

@torch.no_grad()
def evaluate(model, backbone, loader, criterion, device):
    """Run full evaluation on a dataloader. Returns loss, mIoU, mDice, pixel_acc, per-class IoU."""
    model.eval()

    total_loss = 0
    all_iou = []
    all_dice = []
    all_acc = []
    all_class_iou = []

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        # Forward through frozen backbone
        features = backbone.forward_features(imgs)["x_norm_patchtokens"]
        logits = model(features)
        outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)

        labels = labels.squeeze(dim=1).long()

        loss = criterion(outputs, labels)
        total_loss += loss.item()

        miou, class_iou = compute_iou(outputs, labels, N_CLASSES)
        mdice, _ = compute_dice(outputs, labels, N_CLASSES)
        acc = compute_pixel_accuracy(outputs, labels)

        all_iou.append(miou)
        all_dice.append(mdice)
        all_acc.append(acc)
        all_class_iou.append(class_iou)

    model.train()

    avg_class_iou = np.nanmean(all_class_iou, axis=0)
    return {
        "loss": total_loss / len(loader),
        "miou": np.nanmean(all_iou),
        "mdice": np.nanmean(all_dice),
        "pixel_acc": np.mean(all_acc),
        "class_iou": avg_class_iou,
    }


# ============================================================================
# PLOTTING & REPORTING
# ============================================================================

def save_training_plots(history, output_dir):
    """Save loss, IoU, Dice, and accuracy plots."""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Val', linewidth=2)
    axes[0, 0].set_title('Loss', fontsize=14)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # IoU
    axes[0, 1].plot(history['train_iou'], label='Train', linewidth=2)
    axes[0, 1].plot(history['val_iou'], label='Val', linewidth=2)
    axes[0, 1].set_title('Mean IoU', fontsize=14)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Dice
    axes[1, 0].plot(history['train_dice'], label='Train', linewidth=2)
    axes[1, 0].plot(history['val_dice'], label='Val', linewidth=2)
    axes[1, 0].set_title('Mean Dice', fontsize=14)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Pixel Accuracy
    axes[1, 1].plot(history['train_acc'], label='Train', linewidth=2)
    axes[1, 1].plot(history['val_acc'], label='Val', linewidth=2)
    axes[1, 1].set_title('Pixel Accuracy', fontsize=14)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('Training Metrics', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=150)
    plt.close()
    print(f"  📊 Saved training curves → {output_dir}/training_curves.png")


def save_per_class_iou_chart(class_iou, output_dir, title="Per-Class IoU"):
    """Save bar chart of per-class IoU scores."""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    valid_iou = [iou if not np.isnan(iou) else 0 for iou in class_iou]
    bars = ax.bar(range(N_CLASSES), valid_iou,
                  color=[COLOR_PALETTE[i] / 255.0 for i in range(N_CLASSES)],
                  edgecolor='black', linewidth=0.5)

    ax.set_xticks(range(N_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=11)
    ax.set_ylabel('IoU', fontsize=12)
    ax.set_ylim(0, 1)

    mean_val = np.nanmean(class_iou)
    ax.axhline(y=mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.4f}')
    ax.legend(fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar, val in zip(bars, valid_iou):
        if val > 0.01:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_iou.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Saved per-class IoU chart → {output_dir}/per_class_iou.png")


def save_metrics_report(history, best_epoch, best_class_iou, output_dir):
    """Save a text report of all metrics."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'training_report.txt')

    with open(filepath, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("  TRAINING REPORT — Desert Semantic Segmentation\n")
        f.write("=" * 60 + "\n\n")

        f.write("BEST RESULTS:\n")
        f.write(f"  Best Val mIoU:      {max(history['val_iou']):.4f} (Epoch {best_epoch})\n")
        f.write(f"  Best Val mDice:     {max(history['val_dice']):.4f}\n")
        f.write(f"  Best Val Accuracy:  {max(history['val_acc']):.4f}\n")
        f.write(f"  Lowest Val Loss:    {min(history['val_loss']):.4f}\n\n")

        f.write("FINAL EPOCH RESULTS:\n")
        f.write(f"  Train Loss:     {history['train_loss'][-1]:.4f}\n")
        f.write(f"  Val Loss:       {history['val_loss'][-1]:.4f}\n")
        f.write(f"  Train mIoU:     {history['train_iou'][-1]:.4f}\n")
        f.write(f"  Val mIoU:       {history['val_iou'][-1]:.4f}\n")
        f.write(f"  Train mDice:    {history['train_dice'][-1]:.4f}\n")
        f.write(f"  Val mDice:      {history['val_dice'][-1]:.4f}\n")
        f.write(f"  Train Accuracy: {history['train_acc'][-1]:.4f}\n")
        f.write(f"  Val Accuracy:   {history['val_acc'][-1]:.4f}\n\n")

        f.write("PER-CLASS IoU (Best Epoch):\n")
        f.write("-" * 40 + "\n")
        for i, name in enumerate(CLASS_NAMES):
            iou_val = best_class_iou[i]
            iou_str = f"{iou_val:.4f}" if not np.isnan(iou_val) else "N/A"
            f.write(f"  {name:<20}: {iou_str}\n")
        f.write(f"\n  Mean IoU: {np.nanmean(best_class_iou):.4f}\n\n")

        f.write("PER-EPOCH HISTORY:\n")
        f.write("-" * 90 + "\n")
        headers = ['Epoch', 'TrLoss', 'VlLoss', 'TrIoU', 'VlIoU', 'TrDice', 'VlDice', 'TrAcc', 'VlAcc']
        f.write("{:<7} {:<9} {:<9} {:<9} {:<9} {:<9} {:<9} {:<9} {:<9}\n".format(*headers))
        f.write("-" * 90 + "\n")
        for i in range(len(history['train_loss'])):
            f.write("{:<7} {:<9.4f} {:<9.4f} {:<9.4f} {:<9.4f} {:<9.4f} {:<9.4f} {:<9.4f} {:<9.4f}\n".format(
                i + 1,
                history['train_loss'][i], history['val_loss'][i],
                history['train_iou'][i], history['val_iou'][i],
                history['train_dice'][i], history['val_dice'][i],
                history['train_acc'][i], history['val_acc'][i],
            ))

    print(f"  📄 Saved training report → {filepath}")


def save_sample_predictions(model, backbone, loader, device, output_dir, num_samples=10):
    """Save side-by-side comparison images: input | ground truth | prediction."""
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    count = 0

    with torch.no_grad():
        for imgs, labels in loader:
            if count >= num_samples:
                break

            imgs, labels = imgs.to(device), labels.to(device)
            features = backbone.forward_features(imgs)["x_norm_patchtokens"]
            logits = model(features)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            preds = torch.argmax(outputs, dim=1)

            labels = labels.squeeze(dim=1).long()

            for i in range(imgs.shape[0]):
                if count >= num_samples:
                    break

                # Denormalize image
                img_np = imgs[i].cpu().numpy()
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img_np = np.moveaxis(img_np, 0, -1)
                img_np = np.clip(img_np * std + mean, 0, 1)

                gt_color = mask_to_color(labels[i].cpu().numpy().astype(np.uint8))
                pred_color = mask_to_color(preds[i].cpu().numpy().astype(np.uint8))

                fig, axes = plt.subplots(1, 3, figsize=(18, 6))
                axes[0].imshow(img_np)
                axes[0].set_title('Input Image', fontsize=13)
                axes[0].axis('off')

                axes[1].imshow(gt_color)
                axes[1].set_title('Ground Truth', fontsize=13)
                axes[1].axis('off')

                axes[2].imshow(pred_color)
                axes[2].set_title('Prediction', fontsize=13)
                axes[2].axis('off')

                plt.suptitle(f'Sample {count + 1}', fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'sample_{count + 1}.png'), dpi=150, bbox_inches='tight')
                plt.close()
                count += 1

    print(f"  🖼️  Saved {count} sample predictions → {output_dir}/")
    model.train()


def generate_test_predictions(model, backbone, test_dir, device, output_dir):
    """Generate predictions for ALL test images and save them for submission."""
    os.makedirs(os.path.join(output_dir, 'masks'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'masks_color'), exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_images_dir = os.path.join(test_dir, 'Color_Images')
    image_files = sorted(os.listdir(test_images_dir))

    model.eval()
    print(f"\n  🔮 Generating predictions for {len(image_files)} test images...")

    with torch.no_grad():
        for img_name in tqdm(image_files, desc="  Predicting"):
            img_path = os.path.join(test_images_dir, img_name)
            image = Image.open(img_path).convert("RGB")
            img_tensor = transform(image).unsqueeze(0).to(device)

            features = backbone.forward_features(img_tensor)["x_norm_patchtokens"]
            logits = model(features)
            outputs = F.interpolate(logits, size=img_tensor.shape[2:], mode="bilinear", align_corners=False)
            pred = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            # Save raw mask (class IDs 0-9)
            base_name = os.path.splitext(img_name)[0]
            pred_img = Image.fromarray(pred)
            pred_img.save(os.path.join(output_dir, 'masks', f'{base_name}_pred.png'))

            # Save colored mask
            pred_color = mask_to_color(pred)
            cv2.imwrite(
                os.path.join(output_dir, 'masks_color', f'{base_name}_pred_color.png'),
                cv2.cvtColor(pred_color, cv2.COLOR_RGB2BGR)
            )

    model.train()
    print(f"  ✅ Saved test predictions → {output_dir}/masks/ and {output_dir}/masks_color/")


# ============================================================================
# MAIN — RUNS EVERYTHING
# ============================================================================

def main():
    print("=" * 60)
    print("  🏜️  Desert Semantic Segmentation — Training")
    print("=" * 60)

    # --- Setup ---
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  🖥️  Device: {device}")
    if device.type == 'cpu':
        print("  ⚠️  WARNING: Training on CPU is VERY slow!")
        print("     → Runtime → Change runtime type → GPU")

    output_dir = "train_stats"
    os.makedirs(output_dir, exist_ok=True)

    # --- Transforms ---
    train_transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    mask_transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),
    ])

    # --- Datasets ---
    print(f"\n  📂 Loading datasets...")
    trainset = MaskDataset(TRAIN_DIR, transform=train_transform, mask_transform=mask_transform, augment=True)
    valset = MaskDataset(VAL_DIR, transform=train_transform, mask_transform=mask_transform, augment=False)

    train_loader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(valset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    print(f"  ✅ Train: {len(trainset)} images")
    print(f"  ✅ Val:   {len(valset)} images")

    # --- Load DINOv2 Backbone ---
    print(f"\n  🧠 Loading DINOv2 backbone ({BACKBONE_SIZE})...")
    backbone_arch = BACKBONE_ARCHS[BACKBONE_SIZE]
    backbone_name = f"dinov2_{backbone_arch}"
    backbone = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model=backbone_name)
    backbone.eval()
    backbone.to(device)
    print(f"  ✅ Backbone loaded: {backbone_name}")

    # Probe embedding dimension
    with torch.no_grad():
        sample_imgs, _ = next(iter(train_loader))
        sample_out = backbone.forward_features(sample_imgs.to(device))["x_norm_patchtokens"]
        n_embedding = sample_out.shape[2]
    print(f"  📐 Embedding dim: {n_embedding}, Patch grid: {TOKEN_H}×{TOKEN_W}")

    # --- Create Segmentation Head ---
    classifier = SegmentationHeadConvNeXt(
        in_channels=n_embedding,
        out_channels=N_CLASSES,
        tokenW=TOKEN_W,
        tokenH=TOKEN_H
    )
    classifier = classifier.to(device)

    total_params = sum(p.numel() for p in classifier.parameters())
    print(f"  🔧 Segmentation head: {total_params:,} trainable params")

    # --- Loss & Optimizer ---
    criterion = CombinedLoss(num_classes=N_CLASSES, dice_weight=1.0)
    optimizer = optim.Adam(classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    # --- Training Loop ---
    print(f"\n{'=' * 60}")
    print(f"  🚀 Starting Training — {N_EPOCHS} epochs")
    print(f"{'=' * 60}")

    history = {
        'train_loss': [], 'val_loss': [],
        'train_iou': [], 'val_iou': [],
        'train_dice': [], 'val_dice': [],
        'train_acc': [], 'val_acc': [],
    }

    best_miou = 0.0
    best_epoch = 0
    best_class_iou = np.zeros(N_CLASSES)

    for epoch in range(1, N_EPOCHS + 1):
        print(f"\n{'─' * 60}")
        print(f"  Epoch {epoch}/{N_EPOCHS}  (lr: {optimizer.param_groups[0]['lr']:.2e})")
        print(f"{'─' * 60}")

        # --- Train ---
        classifier.train()
        train_losses = []

        pbar = tqdm(train_loader, desc="  Train", leave=False, unit="batch")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)

            with torch.no_grad():
                features = backbone.forward_features(imgs)["x_norm_patchtokens"]

            logits = classifier(features)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            labels = labels.squeeze(dim=1).long()

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            train_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # --- Evaluate Train & Val ---
        train_metrics = evaluate(classifier, backbone, train_loader, criterion, device)
        val_metrics = evaluate(classifier, backbone, val_loader, criterion, device)

        # Store history
        history['train_loss'].append(np.mean(train_losses))
        history['val_loss'].append(val_metrics['loss'])
        history['train_iou'].append(train_metrics['miou'])
        history['val_iou'].append(val_metrics['miou'])
        history['train_dice'].append(train_metrics['mdice'])
        history['val_dice'].append(val_metrics['mdice'])
        history['train_acc'].append(train_metrics['pixel_acc'])
        history['val_acc'].append(val_metrics['pixel_acc'])

        # Update LR scheduler
        scheduler.step(val_metrics['miou'])

        # Print epoch summary
        print(f"\n  📉 Loss:  train={np.mean(train_losses):.4f}  val={val_metrics['loss']:.4f}")
        print(f"  📊 mIoU:  train={train_metrics['miou']:.4f}  val={val_metrics['miou']:.4f}")
        print(f"  🎲 mDice: train={train_metrics['mdice']:.4f}  val={val_metrics['mdice']:.4f}")
        print(f"  🎯 Acc:   train={train_metrics['pixel_acc']:.4f}  val={val_metrics['pixel_acc']:.4f}")

        # Per-class IoU for this epoch
        print(f"\n  Per-class Val IoU:")
        for i, name in enumerate(CLASS_NAMES):
            iou_val = val_metrics['class_iou'][i]
            if not np.isnan(iou_val):
                bar = "█" * int(iou_val * 20)
                print(f"    {name:<20}: {iou_val:.4f} {bar}")
            else:
                print(f"    {name:<20}: N/A")

        # Save best model
        if val_metrics['miou'] > best_miou:
            best_miou = val_metrics['miou']
            best_epoch = epoch
            best_class_iou = val_metrics['class_iou']
            torch.save(classifier.state_dict(), "segmentation_head.pth")
            print(f"\n  💾 NEW BEST MODEL SAVED! (mIoU: {best_miou:.4f})")

    # --- Post-Training ---
    print(f"\n{'=' * 60}")
    print(f"  ✅ Training Complete!")
    print(f"{'=' * 60}")
    print(f"  Best Val mIoU: {best_miou:.4f} (Epoch {best_epoch})")

    # Save plots and reports
    print(f"\n  📊 Saving training artifacts...")
    save_training_plots(history, output_dir)
    save_per_class_iou_chart(best_class_iou, output_dir, title=f"Best Per-Class IoU (Epoch {best_epoch}, mIoU={best_miou:.4f})")
    save_metrics_report(history, best_epoch, best_class_iou, output_dir)

    # Save sample predictions on validation set
    print(f"\n  🖼️  Saving sample prediction comparisons...")
    classifier.load_state_dict(torch.load("segmentation_head.pth", map_location=device))
    save_sample_predictions(classifier, backbone, val_loader, device, os.path.join(output_dir, 'samples'), num_samples=10)

    # Generate test predictions for submission
    if os.path.exists(TEST_DIR):
        print(f"\n  🔮 Generating test predictions for submission...")
        generate_test_predictions(classifier, backbone, TEST_DIR, device, "predictions")

    # Also save last epoch model as backup
    torch.save(classifier.state_dict(), "last_model.pth")

    # --- Download Instructions ---
    print(f"\n{'=' * 60}")
    print(f"  📥 DOWNLOAD THESE FILES:")
    print(f"{'=' * 60}")
    print(f"  1. segmentation_head.pth  — best model weights (~800KB)")
    print(f"  2. train_stats/           — training plots + metrics report")
    print(f"  3. predictions/           — test set predictions for submission")
    print(f"")
    print(f"  HOW TO DOWNLOAD:")
    print(f"  Option 1: Click 📁 in left sidebar → right-click → Download")
    print(f"  Option 2: Run in a new cell:")
    print(f"    from google.colab import files")
    print(f"    files.download('segmentation_head.pth')")
    print(f"")
    print(f"  To download folders, ZIP them first:")
    print(f"    !zip -r train_stats.zip train_stats/")
    print(f"    !zip -r predictions.zip predictions/")
    print(f"    files.download('train_stats.zip')")
    print(f"    files.download('predictions.zip')")
    print(f"{'=' * 60}")


# ============================================================================
# RUN
# ============================================================================
if __name__ == "__main__":
    main()
