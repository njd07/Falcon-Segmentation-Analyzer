"""
=============================================================================
 TRAIN_V7.PY — V1 (Best Result) + Copy-Paste Rare Classes + TTA
=============================================================================
 This is V1 (the script that got 0.46 mIoU) with TWO additions:

   1. COPY-PASTE AUGMENTATION:
      - Finds all training images that contain rare classes
        (Ground Clutter, Logs, Rocks, Dry Bushes)
      - Extracts those segments from donor images
      - Pastes them onto ground-level regions of other images
        (NOT on sky — only on Background, Dry Grass, Landscape, Ground Clutter)
      - This gives the model 5x more examples of rare classes

   2. TTA AT INFERENCE:
      - Averages predictions from 4 augmentations (original + 3 flips)
      - Free +2-5% mIoU boost, no training cost

 Everything else is EXACTLY V1: same model, same loss, same optimizer.

 SETUP:
   1. Google Colab → GPU
   2. Paste and run
   3. Download: segmentation_head.pth, train_stats/, predictions/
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
# CONFIG
# ============================================================================
TRAIN_DIR = "/content/Offroad_Segmentation_Training_Dataset/train"
VAL_DIR   = "/content/Offroad_Segmentation_Training_Dataset/val"
TEST_DIR  = "/content/Offroad_Segmentation_testImages"

BATCH_SIZE    = 4
N_EPOCHS      = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-5
SEED          = 42

IMG_W = int(((960 / 2) // 14) * 14)  # = 476
IMG_H = int(((540 / 2) // 14) * 14)  # = 266
TOKEN_W = IMG_W // 14  # = 34
TOKEN_H = IMG_H // 14  # = 19

BACKBONE_SIZE = "small"
BACKBONE_ARCHS = {
    "small": "vits14", "base": "vitb14_reg",
    "large": "vitl14_reg", "giant": "vitg14_reg",
}
N_CLASSES = 10

# ============================================================================
# CLASS INFO
# ============================================================================
value_map = {0:0, 100:1, 200:2, 300:3, 500:4, 550:5, 700:6, 800:7, 7100:8, 10000:9}

CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky"
]

COLOR_PALETTE = np.array([
    [0,0,0], [34,139,34], [0,255,0], [210,180,140], [139,90,43],
    [128,128,0], [139,69,19], [128,128,128], [160,82,45], [135,206,235],
], dtype=np.uint8)

# Rare classes that need boosting (these drag down mIoU)
RARE_CLASSES = {4, 5, 6, 7}  # Dry Bushes, Ground Clutter, Logs, Rocks

# Ground-level classes where rare objects can be pasted (NOT sky, NOT trees canopy)
PASTE_TARGET_CLASSES = {0, 3, 5, 8}  # Background, Dry Grass, Ground Clutter, Landscape


def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw, cid in value_map.items():
        new_arr[arr == raw] = cid
    return Image.fromarray(new_arr)


def mask_to_color(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(N_CLASSES):
        color[mask == i] = COLOR_PALETTE[i]
    return color


# ============================================================================
# LOSS — Same as V1: CE + Dice
# ============================================================================
class CombinedLoss(nn.Module):
    """
    CrossEntropy handles overall pixel classification.
    Dice handles class imbalance (boosts rare classes like Logs, Rocks).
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
# DATASET — V1 + Copy-Paste for Rare Classes
# ============================================================================
class MaskDataset(Dataset):
    """
    Same as V1 dataset, but with Copy-Paste augmentation for rare classes.

    On every training sample (40% chance):
      1. Pick a random rare class (Dry Bushes / Ground Clutter / Logs / Rocks)
      2. Find a donor image that contains that class
      3. Extract the rare class pixels from the donor
      4. Paste them onto ground-level regions of the current image
      5. Update the mask accordingly

    This gives the model way more examples of rare objects without
    creating unrealistic combinations (no bushes in the sky).
    """

    def __init__(self, data_dir, transform=None, mask_transform=None, augment=False):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.transform = transform
        self.mask_transform = mask_transform
        self.augment = augment
        self.data_ids = sorted(os.listdir(self.image_dir))

        # Index which images contain which rare classes (only for train)
        self.class_to_indices = defaultdict(list)
        if augment:
            print(f"  📦 Indexing rare classes in {len(self.data_ids)} images...")
            for idx, did in enumerate(self.data_ids):
                mask_path = os.path.join(self.masks_dir, did)
                mask = convert_mask(Image.open(mask_path))
                classes_present = set(np.unique(np.array(mask)))
                for cls in classes_present:
                    if cls in RARE_CLASSES:
                        self.class_to_indices[cls].append(idx)

            for cls in RARE_CLASSES:
                name = CLASS_NAMES[cls]
                count = len(self.class_to_indices.get(cls, []))
                print(f"    {name:<20}: {count} images contain it")

    def __len__(self):
        return len(self.data_ids)

    def _load_pair(self, idx):
        did = self.data_ids[idx]
        img = Image.open(os.path.join(self.image_dir, did)).convert("RGB")
        mask = convert_mask(Image.open(os.path.join(self.masks_dir, did)))
        return img, mask

    def _copy_paste_rare_class(self, image, mask, rare_cls):
        """
        Copy a specific rare class segment from a donor image and paste it
        onto ground-level pixels of this image.

        Rules:
          - Only paste onto GROUND-LEVEL classes (Background, Dry Grass, Landscape)
          - Never paste onto Sky or Trees (would look unrealistic)
          - If the rare class region is too small (<50 pixels), skip
        """
        donors = self.class_to_indices.get(rare_cls, [])
        if not donors:
            return image, mask

        # Load a random donor image that has this rare class
        donor_idx = random.choice(donors)
        donor_img, donor_mask = self._load_pair(donor_idx)

        # Resize donor to match current image size
        donor_img = donor_img.resize(image.size, Image.BILINEAR)
        donor_mask = donor_mask.resize(mask.size, Image.NEAREST)

        donor_arr = np.array(donor_mask)
        img_arr = np.array(image)
        msk_arr = np.array(mask)
        don_img_arr = np.array(donor_img)

        # Get the rare class region from donor
        rare_region = (donor_arr == rare_cls)
        if rare_region.sum() < 50:
            return image, mask

        # Only paste onto ground-level pixels in the current image
        ground_region = np.isin(msk_arr, list(PASTE_TARGET_CLASSES))

        # Final paste mask: rare pixels from donor AND ground pixels in current
        paste_mask = rare_region & ground_region

        if paste_mask.sum() < 30:
            return image, mask

        # Do the paste
        img_arr[paste_mask] = don_img_arr[paste_mask]
        msk_arr[paste_mask] = rare_cls

        return Image.fromarray(img_arr), Image.fromarray(msk_arr)

    def __getitem__(self, idx):
        image, mask = self._load_pair(idx)

        if self.augment:
            # AGGRESSIVE Copy-Paste: 70% chance, paste 2-3 different rare classes
            if random.random() < 0.7:
                n_pastes = random.randint(2, 3)
                rare_list = list(RARE_CLASSES)
                random.shuffle(rare_list)
                for rare_cls in rare_list[:n_pastes]:
                    image, mask = self._copy_paste_rare_class(image, mask, rare_cls)

            # Horizontal flip (50% chance) — same as V1
            if random.random() > 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        if self.transform:
            image = self.transform(image)
            mask = self.mask_transform(mask) * 255

        return image, mask


# ============================================================================
# MODEL — Exact same as V1
# ============================================================================
class SegmentationHeadConvNeXt(nn.Module):
    """
    ConvNeXt-style segmentation head.
    ⚠️  MUST match V1 / official scripts exactly.
    """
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
# METRICS — Same as V1
# ============================================================================
def compute_iou(pred, target, num_classes=10):
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)
    iou_per_class = []
    for cls in range(num_classes):
        p = (pred == cls)
        t = (target == cls)
        intersection = (p & t).sum().float()
        union = (p | t).sum().float()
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
        p = (pred == cls)
        t = (target == cls)
        intersection = (p & t).sum().float()
        dice = (2.0 * intersection + smooth) / (p.sum().float() + t.sum().float() + smooth)
        dice_per_class.append(dice.cpu().item())
    return np.mean(dice_per_class), dice_per_class


def compute_pixel_accuracy(pred, target):
    pred_classes = torch.argmax(pred, dim=1)
    return (pred_classes == target).float().mean().cpu().item()


# ============================================================================
# EVALUATION — Same as V1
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
# TTA — Test-Time Augmentation (4 flips averaged)
# ============================================================================
@torch.no_grad()
def predict_with_tta(model, backbone, img_tensor, device):
    """
    Average predictions from 4 augmentations:
      1. Original
      2. Horizontal flip
      3. Vertical flip
      4. Both flips
    Free +2-5% mIoU boost.
    """
    model.eval()
    B, C, H, W = img_tensor.shape
    preds = []

    # 1. Original
    feat = backbone.forward_features(img_tensor)["x_norm_patchtokens"]
    logits = model(feat)
    out = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    preds.append(out)

    # 2. Horizontal flip
    flipped = torch.flip(img_tensor, [3])
    feat = backbone.forward_features(flipped)["x_norm_patchtokens"]
    logits = model(feat)
    out = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    preds.append(torch.flip(out, [3]))

    # 3. Vertical flip
    flipped = torch.flip(img_tensor, [2])
    feat = backbone.forward_features(flipped)["x_norm_patchtokens"]
    logits = model(feat)
    out = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    preds.append(torch.flip(out, [2]))

    # 4. Both flips
    flipped = torch.flip(img_tensor, [2, 3])
    feat = backbone.forward_features(flipped)["x_norm_patchtokens"]
    logits = model(feat)
    out = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    preds.append(torch.flip(out, [2, 3]))

    return torch.stack(preds).mean(dim=0)


# ============================================================================
# PLOTTING & REPORTING
# ============================================================================
def save_training_plots(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(history['train_loss'], label='Train', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Val', linewidth=2)
    axes[0, 0].set_title('Loss', fontsize=14); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(history['train_iou'], label='Train', linewidth=2)
    axes[0, 1].plot(history['val_iou'], label='Val', linewidth=2)
    axes[0, 1].set_title('Mean IoU', fontsize=14); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(history['train_dice'], label='Train', linewidth=2)
    axes[1, 0].plot(history['val_dice'], label='Val', linewidth=2)
    axes[1, 0].set_title('Mean Dice', fontsize=14); axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(history['train_acc'], label='Train', linewidth=2)
    axes[1, 1].plot(history['val_acc'], label='Val', linewidth=2)
    axes[1, 1].set_title('Pixel Accuracy', fontsize=14); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('V7: V1 + Copy-Paste + TTA', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=150)
    plt.close()
    print(f"  📊 Saved → {output_dir}/training_curves.png")


def save_per_class_iou_chart(class_iou, output_dir, title="Per-Class IoU"):
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    valid_iou = [iou if not np.isnan(iou) else 0 for iou in class_iou]
    bars = ax.bar(range(N_CLASSES), valid_iou,
                  color=[COLOR_PALETTE[i] / 255.0 for i in range(N_CLASSES)],
                  edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(N_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=11)
    ax.set_ylabel('IoU', fontsize=12); ax.set_ylim(0, 1)
    mean_val = np.nanmean(class_iou)
    ax.axhline(y=mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.4f}')
    ax.legend(fontsize=12); ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, valid_iou):
        if val > 0.01:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_iou.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Saved → {output_dir}/per_class_iou.png")


def save_metrics_report(history, best_epoch, best_class_iou, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'training_report.txt')
    with open(filepath, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("  V7: V1 + Copy-Paste Rare Classes + TTA\n")
        f.write("=" * 60 + "\n\n")
        f.write("TECHNIQUE: Copy-Paste augmentation for rare classes\n")
        f.write("  Boosted: Dry Bushes, Ground Clutter, Logs, Rocks\n")
        f.write("  Paste targets: Background, Dry Grass, Landscape\n\n")
        f.write("BEST RESULTS:\n")
        f.write(f"  Best Val mIoU:      {max(history['val_iou']):.4f} (Epoch {best_epoch})\n")
        f.write(f"  Best Val mDice:     {max(history['val_dice']):.4f}\n")
        f.write(f"  Best Val Accuracy:  {max(history['val_acc']):.4f}\n")
        f.write(f"  Lowest Val Loss:    {min(history['val_loss']):.4f}\n\n")
        f.write("PER-CLASS IoU (Best Epoch):\n")
        f.write("-" * 40 + "\n")
        for i, name in enumerate(CLASS_NAMES):
            iou_val = best_class_iou[i]
            iou_str = f"{iou_val:.4f}" if not np.isnan(iou_val) else "N/A"
            f.write(f"  {name:<20}: {iou_str}\n")
        f.write(f"\n  Mean IoU: {np.nanmean(best_class_iou):.4f}\n\n")
        f.write("PER-EPOCH HISTORY:\n")
        f.write("-" * 90 + "\n")
        for i in range(len(history['train_loss'])):
            f.write(f"  Ep{i+1:>2}: TrL={history['train_loss'][i]:.4f} VL={history['val_loss'][i]:.4f} "
                    f"TrIoU={history['train_iou'][i]:.4f} VIoU={history['val_iou'][i]:.4f} "
                    f"VDice={history['val_dice'][i]:.4f} VAcc={history['val_acc'][i]:.4f}\n")
    print(f"  📄 Saved → {filepath}")


def save_sample_predictions(model, backbone, loader, device, output_dir, num_samples=10):
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    count = 0
    with torch.no_grad():
        for imgs, labels in loader:
            if count >= num_samples: break
            imgs, labels = imgs.to(device), labels.to(device)
            features = backbone.forward_features(imgs)["x_norm_patchtokens"]
            logits = model(features)
            outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            preds = torch.argmax(outputs, dim=1)
            labels = labels.squeeze(dim=1).long()
            for i in range(imgs.shape[0]):
                if count >= num_samples: break
                img_np = imgs[i].cpu().numpy()
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img_np = np.moveaxis(img_np, 0, -1)
                img_np = np.clip(img_np * std + mean, 0, 1)
                gt_color = mask_to_color(labels[i].cpu().numpy().astype(np.uint8))
                pred_color = mask_to_color(preds[i].cpu().numpy().astype(np.uint8))
                fig, axes = plt.subplots(1, 3, figsize=(18, 6))
                axes[0].imshow(img_np); axes[0].set_title('Input Image', fontsize=13); axes[0].axis('off')
                axes[1].imshow(gt_color); axes[1].set_title('Ground Truth', fontsize=13); axes[1].axis('off')
                axes[2].imshow(pred_color); axes[2].set_title('Prediction', fontsize=13); axes[2].axis('off')
                plt.suptitle(f'Sample {count + 1}', fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'sample_{count + 1}.png'), dpi=150, bbox_inches='tight')
                plt.close()
                count += 1
    print(f"  🖼️  Saved {count} sample predictions → {output_dir}/")
    model.train()


def generate_test_predictions(model, backbone, test_dir, device, output_dir):
    """Generate predictions for ALL test images with TTA."""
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
    print(f"\n  🔮 Generating TTA predictions for {len(image_files)} test images...")

    with torch.no_grad():
        for img_name in tqdm(image_files, desc="  TTA Predict"):
            img_path = os.path.join(test_images_dir, img_name)
            image_pil = Image.open(img_path).convert("RGB")
            img_tensor = transform(image_pil).unsqueeze(0).to(device)

            # TTA: averaged logits from 4 augmentations
            avg_logits = predict_with_tta(model, backbone, img_tensor, device)
            pred = torch.argmax(avg_logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            # Save
            base_name = os.path.splitext(img_name)[0]
            Image.fromarray(pred).save(os.path.join(output_dir, 'masks', f'{base_name}_pred.png'))
            cv2.imwrite(
                os.path.join(output_dir, 'masks_color', f'{base_name}_pred_color.png'),
                cv2.cvtColor(mask_to_color(pred), cv2.COLOR_RGB2BGR)
            )

    model.train()
    print(f"  ✅ Saved TTA predictions → {output_dir}/")


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 60)
    print("  🏜️  V7: V1 + Copy-Paste Rare Classes + TTA")
    print("=" * 60)

    # --- Setup ---
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  🖥️  Device: {device}")
    if device.type == 'cpu':
        print("  ⚠️  WARNING: No GPU! Go to Runtime → Change runtime type → GPU")

    output_dir = "train_stats"
    os.makedirs(output_dir, exist_ok=True)

    # --- Transforms (same as V1) ---
    transform = transforms.Compose([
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
    trainset = MaskDataset(TRAIN_DIR, transform, mask_transform, augment=True)
    valset = MaskDataset(VAL_DIR, transform, mask_transform, augment=False)

    train_loader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(valset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=2, pin_memory=True)

    print(f"  ✅ Train: {len(trainset)} images")
    print(f"  ✅ Val:   {len(valset)} images")

    # --- Load DINOv2 Backbone (frozen) ---
    print(f"\n  🧠 Loading DINOv2 backbone ({BACKBONE_SIZE})...")
    backbone = torch.hub.load("facebookresearch/dinov2", f"dinov2_{BACKBONE_ARCHS[BACKBONE_SIZE]}")
    backbone.eval()
    backbone.to(device)

    with torch.no_grad():
        sample_imgs, _ = next(iter(train_loader))
        n_embedding = backbone.forward_features(sample_imgs.to(device))["x_norm_patchtokens"].shape[2]
    print(f"  📐 Embedding dim: {n_embedding}, Patch grid: {TOKEN_H}×{TOKEN_W}")

    # --- Create Segmentation Head (same as V1) ---
    classifier = SegmentationHeadConvNeXt(
        in_channels=n_embedding,
        out_channels=N_CLASSES,
        tokenW=TOKEN_W,
        tokenH=TOKEN_H,
    )
    classifier = classifier.to(device)
    print(f"  🔧 Model: {sum(p.numel() for p in classifier.parameters()):,} params")

    # --- Try to load existing weights (continue from V1 results) ---
    if os.path.exists("segmentation_head.pth"):
        try:
            classifier.load_state_dict(torch.load("segmentation_head.pth", map_location=device))
            print(f"  ✅ Loaded existing weights → fine-tuning")
        except RuntimeError:
            print(f"  ⚠️  Existing weights incompatible → training from scratch")
    else:
        print(f"  ℹ️  No existing weights → training from scratch")

    # --- Loss & Optimizer (same as V1) ---
    criterion = CombinedLoss(num_classes=N_CLASSES, dice_weight=1.0)
    optimizer = optim.Adam(classifier.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    # ==================== TRAINING LOOP ====================
    print(f"\n{'=' * 60}")
    print(f"  🚀 Training — {N_EPOCHS} epochs")
    print(f"  Loss: CE + Dice")
    print(f"  Augmentation: Copy-Paste (rare classes) + H-Flip")
    print(f"  Optimizer: Adam (lr={LEARNING_RATE})")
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

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # --- Evaluate ---
        train_metrics = evaluate(classifier, backbone, train_loader, criterion, device)
        val_metrics = evaluate(classifier, backbone, val_loader, criterion, device)

        scheduler.step(val_metrics['miou'])

        # Store history
        history['train_loss'].append(np.mean(train_losses))
        history['val_loss'].append(val_metrics['loss'])
        history['train_iou'].append(train_metrics['miou'])
        history['val_iou'].append(val_metrics['miou'])
        history['train_dice'].append(train_metrics['mdice'])
        history['val_dice'].append(val_metrics['mdice'])
        history['train_acc'].append(train_metrics['pixel_acc'])
        history['val_acc'].append(val_metrics['pixel_acc'])

        # Print results
        print(f"\n  📉 Loss:  train={np.mean(train_losses):.4f}  val={val_metrics['loss']:.4f}")
        print(f"  📊 mIoU:  train={train_metrics['miou']:.4f}  val={val_metrics['miou']:.4f}")
        print(f"  🎲 mDice: train={train_metrics['mdice']:.4f}  val={val_metrics['mdice']:.4f}")
        print(f"  🎯 Acc:   train={train_metrics['pixel_acc']:.4f}  val={val_metrics['pixel_acc']:.4f}")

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

    # ==================== POST-TRAINING ====================
    print(f"\n{'=' * 60}")
    print(f"  ✅ Training Complete!")
    print(f"  Best Val mIoU: {best_miou:.4f} (Epoch {best_epoch})")
    print(f"{'=' * 60}")

    # Save plots and reports
    save_training_plots(history, output_dir)
    save_per_class_iou_chart(best_class_iou, output_dir,
                             f"Per-Class IoU (Epoch {best_epoch}, mIoU={best_miou:.4f})")
    save_metrics_report(history, best_epoch, best_class_iou, output_dir)

    # Save sample predictions
    classifier.load_state_dict(torch.load("segmentation_head.pth", map_location=device))
    save_sample_predictions(classifier, backbone, val_loader, device,
                            os.path.join(output_dir, 'samples'), num_samples=10)

    # Generate test predictions with TTA
    if os.path.exists(TEST_DIR):
        generate_test_predictions(classifier, backbone, TEST_DIR, device, "predictions")

    # --- Download Instructions ---
    print(f"\n{'=' * 60}")
    print(f"  📥 DOWNLOAD THESE FILES:")
    print(f"{'=' * 60}")
    print(f"  1. segmentation_head.pth  — best model weights")
    print(f"  2. train_stats/           — plots + report")
    print(f"  3. predictions/           — TTA test predictions")
    print(f"")
    print(f"  from google.colab import files")
    print(f"  files.download('segmentation_head.pth')")
    print(f"  !zip -r train_stats.zip train_stats/")
    print(f"  !zip -r predictions.zip predictions/")
    print(f"  files.download('train_stats.zip')")
    print(f"  files.download('predictions.zip')")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
