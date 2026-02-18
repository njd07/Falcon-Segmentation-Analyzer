"""
=============================================================================
 TEST.PY — Inference & Evaluation Script for V7 Model
=============================================================================
 This script loads a trained segmentation model and:
   1. Evaluates on validation data (with per-class IoU breakdown)
   2. Generates predictions for test images (with TTA)
   3. Saves visualizations (side-by-side comparisons)

 USAGE:
   python test.py                                        # defaults
   python test.py --model_path best_model.pth            # custom weights
   python test.py --data_dir /path/to/test               # custom test dir
   python test.py --output_dir ./my_predictions          # custom output

 In Colab:
   Just paste this script and run. It expects:
   - segmentation_head.pth (trained weights)
   - Dataset at /content/Offroad_Segmentation_testImages/
=============================================================================
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image
import cv2
import os
import argparse
from tqdm import tqdm

# ============================================================================
# CONFIG
# ============================================================================
VAL_DIR  = "/content/Offroad_Segmentation_Training_Dataset/val"
TEST_DIR = "/content/Offroad_Segmentation_testImages"

IMG_W = int(((960 / 2) // 14) * 14)  # = 476
IMG_H = int(((540 / 2) // 14) * 14)  # = 266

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
# DATASET
# ============================================================================
class MaskDataset(Dataset):
    """Dataset with optional ground truth masks."""

    def __init__(self, data_dir, transform, mask_transform=None, has_masks=True):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation') if has_masks else None
        self.transform = transform
        self.mask_transform = mask_transform
        self.has_masks = has_masks
        self.data_ids = sorted(os.listdir(self.image_dir))

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        did = self.data_ids[idx]
        image = Image.open(os.path.join(self.image_dir, did)).convert("RGB")
        image = self.transform(image)

        if self.has_masks and self.masks_dir:
            mask = convert_mask(Image.open(os.path.join(self.masks_dir, did)))
            mask = self.mask_transform(mask) * 255
            return image, mask, did
        else:
            return image, did


# ============================================================================
# MODEL — Same architecture as training (V1/V7 compatible)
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
# METRICS
# ============================================================================
def compute_iou(pred, target, num_classes=10):
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)
    iou_per_class = []
    for cls in range(num_classes):
        p, t = (pred == cls), (target == cls)
        inter = (p & t).sum().float()
        union = (p | t).sum().float()
        if union == 0:
            iou_per_class.append(float('nan'))
        else:
            iou_per_class.append((inter / union).cpu().item())
    return np.nanmean(iou_per_class), iou_per_class


def compute_dice(pred, target, num_classes=10, smooth=1e-6):
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)
    dice_per_class = []
    for cls in range(num_classes):
        p, t = (pred == cls), (target == cls)
        inter = (p & t).sum().float()
        dice_per_class.append(((2 * inter + smooth) / (p.sum().float() + t.sum().float() + smooth)).cpu().item())
    return np.mean(dice_per_class), dice_per_class


def compute_pixel_accuracy(pred, target):
    return (torch.argmax(pred, dim=1) == target).float().mean().cpu().item()


# ============================================================================
# TTA — Test-Time Augmentation (4 flips averaged)
# ============================================================================
@torch.no_grad()
def predict_with_tta(model, backbone, img_tensor, device):
    """Average predictions from 4 augmentations for better mIoU."""
    model.eval()
    B, C, H, W = img_tensor.shape
    preds = []

    # Original
    feat = backbone.forward_features(img_tensor)["x_norm_patchtokens"]
    logits = model(feat)
    out = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    preds.append(out)

    # Horizontal flip
    flipped = torch.flip(img_tensor, [3])
    feat = backbone.forward_features(flipped)["x_norm_patchtokens"]
    logits = model(feat)
    out = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    preds.append(torch.flip(out, [3]))

    # Vertical flip
    flipped = torch.flip(img_tensor, [2])
    feat = backbone.forward_features(flipped)["x_norm_patchtokens"]
    logits = model(feat)
    out = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    preds.append(torch.flip(out, [2]))

    # Both flips
    flipped = torch.flip(img_tensor, [2, 3])
    feat = backbone.forward_features(flipped)["x_norm_patchtokens"]
    logits = model(feat)
    out = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    preds.append(torch.flip(out, [2, 3]))

    return torch.stack(preds).mean(dim=0)


# ============================================================================
# VISUALIZATION
# ============================================================================
def save_comparison(img_tensor, gt_mask, pred_mask, output_path, data_id):
    """Save side-by-side: input | ground truth | prediction."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = np.clip(np.moveaxis(img_tensor.cpu().numpy(), 0, -1) * std + mean, 0, 1)
    gt_color = mask_to_color(gt_mask.cpu().numpy().astype(np.uint8))
    pred_color = mask_to_color(pred_mask.cpu().numpy().astype(np.uint8))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(img); axes[0].set_title('Input Image'); axes[0].axis('off')
    axes[1].imshow(gt_color); axes[1].set_title('Ground Truth'); axes[1].axis('off')
    axes[2].imshow(pred_color); axes[2].set_title('Prediction (TTA)'); axes[2].axis('off')
    plt.suptitle(f'{data_id}', fontsize=13)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_results_summary(results, output_dir):
    """Save evaluation summary + per-class bar chart."""
    os.makedirs(output_dir, exist_ok=True)

    # Text report
    filepath = os.path.join(output_dir, 'evaluation_metrics.txt')
    with open(filepath, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("  EVALUATION RESULTS — V7 (Copy-Paste + TTA)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"  Mean IoU:          {results['mean_iou']:.4f}\n")
        f.write(f"  Mean Dice:         {results['mean_dice']:.4f}\n")
        f.write(f"  Pixel Accuracy:    {results['pixel_acc']:.4f}\n\n")
        f.write("PER-CLASS IoU:\n" + "-" * 40 + "\n")
        for i, name in enumerate(CLASS_NAMES):
            v = results['class_iou'][i]
            f.write(f"  {name:<20}: {v:.4f}\n" if not np.isnan(v) else f"  {name:<20}: N/A\n")
        f.write(f"\n  Mean: {results['mean_iou']:.4f}\n")

    # Bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    valid = [x if not np.isnan(x) else 0 for x in results['class_iou']]
    bars = ax.bar(range(N_CLASSES), valid,
                  color=[COLOR_PALETTE[i] / 255.0 for i in range(N_CLASSES)], edgecolor='black')
    ax.set_xticks(range(N_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    ax.set_ylim(0, 1); ax.set_ylabel('IoU')
    m = results['mean_iou']
    ax.axhline(y=m, color='red', ls='--', lw=2, label=f'Mean: {m:.4f}')
    ax.legend(); ax.set_title('Per-Class IoU (V7 — TTA)', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for bar, v in zip(bars, valid):
        if v > 0.01:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.01,
                    f'{v:.3f}', ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_iou.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n  📊 Saved results → {output_dir}/")


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description='V7 Segmentation — Test & Predict')
    parser.add_argument('--model_path', type=str, default='segmentation_head.pth',
                        help='Path to trained model weights')
    parser.add_argument('--val_dir', type=str, default=VAL_DIR,
                        help='Path to validation dataset (for evaluation)')
    parser.add_argument('--test_dir', type=str, default=TEST_DIR,
                        help='Path to test images (for prediction)')
    parser.add_argument('--output_dir', type=str, default='./predictions',
                        help='Output directory')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_viz', type=int, default=10,
                        help='Number of comparison visualizations to save')
    parser.add_argument('--no_tta', action='store_true',
                        help='Disable TTA (faster but lower quality)')
    parser.add_argument('--skip_val', action='store_true',
                        help='Skip validation evaluation')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'=' * 60}")
    print(f"  🏜️  V7 Segmentation — Test & Predict")
    print(f"{'=' * 60}")
    print(f"  Device:    {device}")
    print(f"  Model:     {args.model_path}")
    print(f"  TTA:       {'OFF' if args.no_tta else 'ON (4 augmentations)'}")

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    mask_transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),
    ])

    # Load backbone
    print(f"\n  🧠 Loading DINOv2 backbone...")
    backbone = torch.hub.load("facebookresearch/dinov2", f"dinov2_{BACKBONE_ARCHS[BACKBONE_SIZE]}")
    backbone.eval().to(device)

    # Get embedding dim
    dummy = torch.randn(1, 3, IMG_H, IMG_W).to(device)
    with torch.no_grad():
        n_emb = backbone.forward_features(dummy)["x_norm_patchtokens"].shape[2]

    # Load model
    print(f"  📦 Loading model from {args.model_path}...")
    classifier = SegmentationHeadConvNeXt(n_emb, N_CLASSES, IMG_W // 14, IMG_H // 14)
    classifier.load_state_dict(torch.load(args.model_path, map_location=device))
    classifier.to(device).eval()
    print(f"  ✅ Model loaded ({sum(p.numel() for p in classifier.parameters()):,} params)")

    # ======================== VALIDATION ========================
    if not args.skip_val and os.path.exists(args.val_dir):
        print(f"\n{'─' * 60}")
        print(f"  📊 Evaluating on validation set...")
        print(f"{'─' * 60}")

        valset = MaskDataset(args.val_dir, transform, mask_transform, has_masks=True)
        val_loader = DataLoader(valset, args.batch_size, shuffle=False, num_workers=2)
        print(f"  Loaded {len(valset)} validation images")

        all_iou, all_dice, all_acc, all_class_iou = [], [], [], []
        viz_count = 0

        os.makedirs(os.path.join(args.output_dir, 'comparisons'), exist_ok=True)

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="  Evaluating"):
                imgs, labels, data_ids = batch
                imgs, labels = imgs.to(device), labels.to(device)

                if args.no_tta:
                    feat = backbone.forward_features(imgs)["x_norm_patchtokens"]
                    logits = classifier(feat)
                    outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
                else:
                    # TTA per image (can't batch different augmentations)
                    outputs_list = []
                    for i in range(imgs.shape[0]):
                        out = predict_with_tta(classifier, backbone, imgs[i:i+1], device)
                        outputs_list.append(out)
                    outputs = torch.cat(outputs_list, dim=0)

                labels_sq = labels.squeeze(1).long()
                preds = torch.argmax(outputs, dim=1)

                miou, ciou = compute_iou(outputs, labels_sq, N_CLASSES)
                mdice, _ = compute_dice(outputs, labels_sq, N_CLASSES)
                acc = compute_pixel_accuracy(outputs, labels_sq)

                all_iou.append(miou)
                all_dice.append(mdice)
                all_acc.append(acc)
                all_class_iou.append(ciou)

                # Save comparison visualizations
                for i in range(imgs.shape[0]):
                    if viz_count < args.num_viz:
                        save_comparison(
                            imgs[i], labels_sq[i], preds[i],
                            os.path.join(args.output_dir, 'comparisons', f'compare_{viz_count+1}.png'),
                            data_ids[i]
                        )
                        viz_count += 1

        results = {
            'mean_iou': np.nanmean(all_iou),
            'mean_dice': np.nanmean(all_dice),
            'pixel_acc': np.mean(all_acc),
            'class_iou': np.nanmean(all_class_iou, axis=0),
        }

        # Print results
        print(f"\n  {'=' * 50}")
        print(f"  EVALUATION RESULTS")
        print(f"  {'=' * 50}")
        print(f"  Mean IoU:       {results['mean_iou']:.4f}")
        print(f"  Mean Dice:      {results['mean_dice']:.4f}")
        print(f"  Pixel Accuracy: {results['pixel_acc']:.4f}")
        print(f"\n  Per-Class IoU:")
        for i, name in enumerate(CLASS_NAMES):
            v = results['class_iou'][i]
            if not np.isnan(v):
                print(f"    {name:<20}: {v:.4f} {'█' * int(v * 20)}")
            else:
                print(f"    {name:<20}: N/A")

        save_results_summary(results, args.output_dir)

    # ======================== TEST PREDICTIONS ========================
    test_dir = args.test_dir
    if os.path.exists(test_dir):
        print(f"\n{'─' * 60}")
        print(f"  🔮 Generating predictions for test images...")
        print(f"{'─' * 60}")

        masks_dir = os.path.join(args.output_dir, 'masks')
        masks_color_dir = os.path.join(args.output_dir, 'masks_color')
        os.makedirs(masks_dir, exist_ok=True)
        os.makedirs(masks_color_dir, exist_ok=True)

        test_images_dir = os.path.join(test_dir, 'Color_Images')
        image_files = sorted(os.listdir(test_images_dir))
        print(f"  Found {len(image_files)} test images")

        with torch.no_grad():
            for img_name in tqdm(image_files, desc="  Predicting (TTA)" if not args.no_tta else "  Predicting"):
                image_pil = Image.open(os.path.join(test_images_dir, img_name)).convert("RGB")
                img_tensor = transform(image_pil).unsqueeze(0).to(device)

                if args.no_tta:
                    feat = backbone.forward_features(img_tensor)["x_norm_patchtokens"]
                    logits = classifier(feat)
                    outputs = F.interpolate(logits, size=img_tensor.shape[2:], mode="bilinear", align_corners=False)
                    pred = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                else:
                    avg_logits = predict_with_tta(classifier, backbone, img_tensor, device)
                    pred = torch.argmax(avg_logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

                base = os.path.splitext(img_name)[0]
                Image.fromarray(pred).save(os.path.join(masks_dir, f'{base}_pred.png'))
                cv2.imwrite(
                    os.path.join(masks_color_dir, f'{base}_pred_color.png'),
                    cv2.cvtColor(mask_to_color(pred), cv2.COLOR_RGB2BGR)
                )

        print(f"  ✅ Saved predictions → {args.output_dir}/")
    else:
        print(f"\n  ⚠️  Test directory not found: {test_dir}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  📥 OUTPUTS:")
    print(f"  {args.output_dir}/")
    print(f"    ├── masks/           — Raw prediction masks (class IDs 0-9)")
    print(f"    ├── masks_color/     — Colored predictions (RGB)")
    print(f"    ├── comparisons/     — Side-by-side visualizations")
    print(f"    ├── evaluation_metrics.txt")
    print(f"    └── per_class_iou.png")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
