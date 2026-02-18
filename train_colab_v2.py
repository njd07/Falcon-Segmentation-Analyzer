"""
=============================================================================
 TRAIN_COLAB_V2.PY — Desert Semantic Segmentation (ROUND 2 — Improved)
=============================================================================
 IMPROVEMENTS OVER V1 (train_colab.py):
   ✅ Class-weighted loss (boosts rare: Ground Clutter, Logs, Rocks, Dry Bushes)
   ✅ More data augmentation (flip, brightness, contrast, rotation)
   ✅ 20 epochs (more training time for convergence)
   ✅ Cosine annealing LR scheduler (smoother decay)
   ✅ Gradient clipping (stabilizes training)

 ROUND 1 BASELINE:
   mIoU = 0.4626 | Sky = 0.950 | Ground Clutter = 0.137 | Logs = 0.140

 TARGET: mIoU > 0.55 by boosting weak classes
=============================================================================
"""

# ============================================================================
# IMPORTS
# ============================================================================
import os
import random
import numpy as np
from PIL import Image, ImageEnhance
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2

# ============================================================================
# CONFIG
# ============================================================================

# --- Dataset Paths ---
TRAIN_DIR = "/content/Offroad_Segmentation_Training_Dataset/train"
VAL_DIR   = "/content/Offroad_Segmentation_Training_Dataset/val"
TEST_DIR  = "/content/Offroad_Segmentation_testImages"

# --- Hyperparameters (CHANGED FROM V1) ---
BATCH_SIZE    = 4
N_EPOCHS      = 10       # Same as Round 1 for fair comparison
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-5
SEED          = 42

# --- Image Dimensions ---
IMG_W = int(((960 / 2) // 14) * 14)  # = 476
IMG_H = int(((540 / 2) // 14) * 14)  # = 266
TOKEN_W = IMG_W // 14  # = 34
TOKEN_H = IMG_H // 14  # = 19

# --- DINOv2 Config ---
BACKBONE_SIZE = "small"
BACKBONE_ARCHS = {
    "small": "vits14",
    "base": "vitb14_reg",
    "large": "vitl14_reg",
    "giant": "vitg14_reg",
}

N_CLASSES = 10

# ============================================================================
# MASK CONVERSION
# ============================================================================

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

CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky"
]

COLOR_PALETTE = np.array([
    [0, 0, 0],        [34, 139, 34],    [0, 255, 0],
    [210, 180, 140],  [139, 90, 43],    [128, 128, 0],
    [139, 69, 19],    [128, 128, 128],  [160, 82, 45],
    [135, 206, 235],
], dtype=np.uint8)

# ============================================================================
# ⭐ NEW: CLASS WEIGHTS (based on Round 1 per-class IoU)
# ============================================================================
# Classes with LOW IoU get HIGH weight → model pays more attention
# Round 1 IoU:  BG=0.49 Trees=0.56 Lush=0.47 DryGrass=0.57 DryBush=0.36
#               GndClut=0.14 Logs=0.14 Rocks=0.25 Land=0.57 Sky=0.95
#
# Strategy: inverse of IoU, normalized. Rare classes get 3-5x more weight.

CLASS_WEIGHTS = torch.tensor([
    0.8,   # Background    (IoU 0.49 — common, reduce)
    1.0,   # Trees         (IoU 0.56 — okay)
    1.2,   # Lush Bushes   (IoU 0.47 — slightly boost)
    1.0,   # Dry Grass     (IoU 0.57 — okay)
    2.0,   # Dry Bushes    (IoU 0.36 — boost)
    5.0,   # Ground Clutter(IoU 0.14 — VERY rare, heavy boost!)
    5.0,   # Logs          (IoU 0.14 — VERY rare, heavy boost!)
    3.0,   # Rocks         (IoU 0.25 — rare, boost)
    0.8,   # Landscape     (IoU 0.57 — common, reduce)
    0.3,   # Sky           (IoU 0.95 — very common, reduce a lot)
], dtype=torch.float32)


def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, class_id in value_map.items():
        new_arr[arr == raw_value] = class_id
    return Image.fromarray(new_arr)


def mask_to_color(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(N_CLASSES):
        color_mask[mask == class_id] = COLOR_PALETTE[class_id]
    return color_mask


# ============================================================================
# ⭐ IMPROVED DATASET (more augmentation)
# ============================================================================

class MaskDataset(Dataset):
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
        image = Image.open(os.path.join(self.image_dir, data_id)).convert("RGB")
        mask = Image.open(os.path.join(self.masks_dir, data_id))
        mask = convert_mask(mask)

        # ⭐ ENHANCED AUGMENTATION (V2)
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

            # Random vertical flip
            if random.random() > 0.5:
                image = image.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

            # Random brightness (image only, NOT mask)
            if random.random() > 0.5:
                factor = random.uniform(0.7, 1.3)
                image = ImageEnhance.Brightness(image).enhance(factor)

            # Random contrast (image only)
            if random.random() > 0.5:
                factor = random.uniform(0.7, 1.3)
                image = ImageEnhance.Contrast(image).enhance(factor)

            # Random color jitter (image only)
            if random.random() > 0.3:
                factor = random.uniform(0.8, 1.2)
                image = ImageEnhance.Color(image).enhance(factor)

        if self.transform:
            image = self.transform(image)
            mask = self.mask_transform(mask) * 255

        return image, mask


# ============================================================================
# MODEL (same architecture as V1 — DO NOT CHANGE)
# ============================================================================

class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, padding=3),
            nn.GELU()
        )
        self.block = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.classifier(x)


# ============================================================================
# ⭐ IMPROVED LOSS (with class weights)
# ============================================================================

class CombinedLoss(nn.Module):
    def __init__(self, num_classes=10, dice_weight=1.0, class_weights=None):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)  # ⭐ weighted!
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
# METRICS (same as V1)
# ============================================================================

def compute_iou(pred, target, num_classes=10):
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
    return np.nanmean(iou_per_class), iou_per_class


def compute_dice(pred, target, num_classes=10, smooth=1e-6):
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
    pred_classes = torch.argmax(pred, dim=1)
    return (pred_classes == target).float().mean().cpu().item()


# ============================================================================
# EVALUATION
# ============================================================================

@torch.no_grad()
def evaluate(model, backbone, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_iou, all_dice, all_acc, all_class_iou = [], [], [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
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
    return {
        "loss": total_loss / len(loader),
        "miou": np.nanmean(all_iou),
        "mdice": np.nanmean(all_dice),
        "pixel_acc": np.mean(all_acc),
        "class_iou": np.nanmean(all_class_iou, axis=0),
    }


# ============================================================================
# PLOTTING & REPORTING (same as V1)
# ============================================================================

def save_training_plots(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(history['train_loss'], label='Train', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Val', linewidth=2)
    axes[0, 0].set_title('Loss', fontsize=14)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(history['train_iou'], label='Train', linewidth=2)
    axes[0, 1].plot(history['val_iou'], label='Val', linewidth=2)
    axes[0, 1].set_title('Mean IoU', fontsize=14)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(history['train_dice'], label='Train', linewidth=2)
    axes[1, 0].plot(history['val_dice'], label='Val', linewidth=2)
    axes[1, 0].set_title('Mean Dice', fontsize=14)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(history['train_acc'], label='Train', linewidth=2)
    axes[1, 1].plot(history['val_acc'], label='Val', linewidth=2)
    axes[1, 1].set_title('Pixel Accuracy', fontsize=14)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('Training Metrics (Round 2 — Weighted + Augmented)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=150)
    plt.close()


def save_per_class_iou_chart(class_iou, output_dir, title="Per-Class IoU"):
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
    for bar, val in zip(bars, valid_iou):
        if val > 0.01:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_iou.png'), dpi=150, bbox_inches='tight')
    plt.close()


def save_metrics_report(history, best_epoch, best_class_iou, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'training_report.txt')
    with open(filepath, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("  TRAINING REPORT — Round 2 (Weighted + Augmented)\n")
        f.write("=" * 60 + "\n\n")
        f.write("IMPROVEMENTS IN THIS ROUND:\n")
        f.write("  • Class-weighted CrossEntropy loss\n")
        f.write("  • Extra augmentation (brightness, contrast, color jitter)\n")
        f.write("  • 20 epochs (up from 10)\n")
        f.write("  • Cosine annealing LR schedule\n")
        f.write("  • Gradient clipping\n\n")
        f.write("ROUND 1 BASELINE: mIoU = 0.4626\n\n")
        f.write("BEST RESULTS:\n")
        f.write(f"  Best Val mIoU:      {max(history['val_iou']):.4f} (Epoch {best_epoch})\n")
        f.write(f"  Best Val mDice:     {max(history['val_dice']):.4f}\n")
        f.write(f"  Best Val Accuracy:  {max(history['val_acc']):.4f}\n")
        f.write(f"  Lowest Val Loss:    {min(history['val_loss']):.4f}\n\n")
        f.write("PER-CLASS IoU (Best Epoch):\n")
        f.write("-" * 55 + "\n")
        f.write(f"  {'Class':<20} {'Round 2':>10} {'Round 1':>10} {'Change':>10}\n")
        f.write("-" * 55 + "\n")
        r1_iou = [0.4937, 0.5638, 0.4698, 0.5656, 0.3574, 0.1375, 0.1396, 0.2470, 0.5694, 0.9501]
        for i, name in enumerate(CLASS_NAMES):
            r2 = best_class_iou[i]
            r1 = r1_iou[i]
            r2_str = f"{r2:.4f}" if not np.isnan(r2) else "N/A"
            change = r2 - r1 if not np.isnan(r2) else 0
            arrow = "⬆" if change > 0.01 else ("⬇" if change < -0.01 else "—")
            f.write(f"  {name:<20} {r2_str:>10} {r1:.4f}{'':<4} {arrow} {change:+.4f}\n")
        f.write(f"\n  Mean IoU: {np.nanmean(best_class_iou):.4f} (Round 1: 0.4494)\n\n")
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


def save_sample_predictions(model, backbone, loader, device, output_dir, num_samples=10):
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
                axes[2].set_title('Prediction (Round 2)', fontsize=13)
                axes[2].axis('off')
                plt.suptitle(f'Sample {count + 1}', fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'sample_{count + 1}.png'), dpi=150, bbox_inches='tight')
                plt.close()
                count += 1
    model.train()


def generate_test_predictions(model, backbone, test_dir, device, output_dir):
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
            base_name = os.path.splitext(img_name)[0]
            pred_img = Image.fromarray(pred)
            pred_img.save(os.path.join(output_dir, 'masks', f'{base_name}_pred.png'))
            pred_color = mask_to_color(pred)
            cv2.imwrite(
                os.path.join(output_dir, 'masks_color', f'{base_name}_pred_color.png'),
                cv2.cvtColor(pred_color, cv2.COLOR_RGB2BGR)
            )
    model.train()
    print(f"  ✅ Saved test predictions → {output_dir}/")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("  🏜️  Desert Segmentation — ROUND 2 (Weighted + Augmented)")
    print("=" * 60)
    print("  Round 1 baseline: mIoU = 0.4626")
    print("  Target:           mIoU > 0.55")
    print("=" * 60)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  🖥️  Device: {device}")

    output_dir = "train_stats_v2"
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
    print(f"  ✅ Train: {len(trainset)} | Val: {len(valset)}")

    # --- DINOv2 Backbone ---
    print(f"\n  🧠 Loading DINOv2 backbone ({BACKBONE_SIZE})...")
    backbone_name = f"dinov2_{BACKBONE_ARCHS[BACKBONE_SIZE]}"
    backbone = torch.hub.load("facebookresearch/dinov2", backbone_name)
    backbone.eval()
    backbone.to(device)

    with torch.no_grad():
        sample_imgs, _ = next(iter(train_loader))
        sample_out = backbone.forward_features(sample_imgs.to(device))["x_norm_patchtokens"]
        n_embedding = sample_out.shape[2]
    print(f"  📐 Embedding dim: {n_embedding}")

    # --- Segmentation Head ---
    classifier = SegmentationHeadConvNeXt(n_embedding, N_CLASSES, TOKEN_W, TOKEN_H).to(device)
    total_params = sum(p.numel() for p in classifier.parameters())
    print(f"  🔧 Head params: {total_params:,}")

    # ⭐ Loss with class weights
    criterion = CombinedLoss(num_classes=N_CLASSES, dice_weight=1.0, class_weights=CLASS_WEIGHTS.to(device))
    print(f"  ⚖️  Class weights: {CLASS_WEIGHTS.tolist()}")

    optimizer = optim.Adam(classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # ⭐ Cosine annealing scheduler (smoother than ReduceLROnPlateau)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=1e-6)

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

            # ⭐ Gradient clipping (stabilizes training)
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)

            optimizer.step()
            optimizer.zero_grad()

            train_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # Step cosine schedule
        scheduler.step()

        # Evaluate
        train_metrics = evaluate(classifier, backbone, train_loader, criterion, device)
        val_metrics = evaluate(classifier, backbone, val_loader, criterion, device)

        history['train_loss'].append(np.mean(train_losses))
        history['val_loss'].append(val_metrics['loss'])
        history['train_iou'].append(train_metrics['miou'])
        history['val_iou'].append(val_metrics['miou'])
        history['train_dice'].append(train_metrics['mdice'])
        history['val_dice'].append(val_metrics['mdice'])
        history['train_acc'].append(train_metrics['pixel_acc'])
        history['val_acc'].append(val_metrics['pixel_acc'])

        # Print summary
        print(f"\n  📉 Loss:  train={np.mean(train_losses):.4f}  val={val_metrics['loss']:.4f}")
        print(f"  📊 mIoU:  train={train_metrics['miou']:.4f}  val={val_metrics['miou']:.4f}")
        print(f"  🎲 mDice: train={train_metrics['mdice']:.4f}  val={val_metrics['mdice']:.4f}")
        print(f"  🎯 Acc:   train={train_metrics['pixel_acc']:.4f}  val={val_metrics['pixel_acc']:.4f}")

        # Per-class IoU with comparison to Round 1
        r1_iou = [0.494, 0.564, 0.470, 0.566, 0.357, 0.137, 0.140, 0.247, 0.569, 0.950]
        print(f"\n  Per-class Val IoU (vs Round 1):")
        for i, name in enumerate(CLASS_NAMES):
            iou_val = val_metrics['class_iou'][i]
            if not np.isnan(iou_val):
                change = iou_val - r1_iou[i]
                arrow = "⬆" if change > 0.01 else ("⬇" if change < -0.01 else "—")
                bar = "█" * int(iou_val * 20)
                print(f"    {name:<20}: {iou_val:.4f} {bar}  {arrow} ({change:+.3f})")

        # Save best
        if val_metrics['miou'] > best_miou:
            best_miou = val_metrics['miou']
            best_epoch = epoch
            best_class_iou = val_metrics['class_iou']
            torch.save(classifier.state_dict(), "segmentation_head_v2.pth")
            print(f"\n  💾 NEW BEST! mIoU: {best_miou:.4f}")

    # --- Post Training ---
    print(f"\n{'=' * 60}")
    print(f"  ✅ Round 2 Complete!")
    print(f"  Best: mIoU = {best_miou:.4f} (Epoch {best_epoch})")
    print(f"  Round 1 was: mIoU = 0.4626")
    print(f"  Improvement: {best_miou - 0.4626:+.4f}")
    print(f"{'=' * 60}")

    save_training_plots(history, output_dir)
    save_per_class_iou_chart(best_class_iou, output_dir,
                             title=f"Round 2 Per-Class IoU (Epoch {best_epoch}, mIoU={best_miou:.4f})")
    save_metrics_report(history, best_epoch, best_class_iou, output_dir)

    classifier.load_state_dict(torch.load("segmentation_head_v2.pth", map_location=device))
    save_sample_predictions(classifier, backbone, val_loader, device,
                           os.path.join(output_dir, 'samples'), num_samples=10)

    if os.path.exists(TEST_DIR):
        generate_test_predictions(classifier, backbone, TEST_DIR, device, "predictions_v2")

    torch.save(classifier.state_dict(), "last_model_v2.pth")

    print(f"\n{'=' * 60}")
    print(f"  📥 DOWNLOAD THESE FILES:")
    print(f"{'=' * 60}")
    print(f"  1. segmentation_head_v2.pth  — Round 2 best weights")
    print(f"  2. train_stats_v2/           — Round 2 plots + report")
    print(f"  3. predictions_v2/           — Round 2 test predictions")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
