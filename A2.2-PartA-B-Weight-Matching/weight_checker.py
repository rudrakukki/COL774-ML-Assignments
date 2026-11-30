import os
import random
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

import albumentations as A
from albumentations.pytorch import ToTensorV2

from tqdm import tqdm


# ============================================================
# 1. Reproducibility
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. Dataset
# ============================================================

class BrainTumorDataset(Dataset):

    def __init__(self, image_dir, mask_dir, transform=None):

        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

        extensions = {".jpg", ".jpeg"}

        self.image_paths = sorted(
            p for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )

        self.mask_paths = []

        for image_path in self.image_paths:

            # Match masks by filename stem, allowing .jpg/.jpeg differences.
            candidates = [
                self.mask_dir / (image_path.stem + ext)
                for ext in [".jpg", ".jpeg", ".JPG", ".JPEG"]
            ]

            mask_path = next(
                (p for p in candidates if p.exists()),
                None
            )

            if mask_path is None:
                raise FileNotFoundError(
                    f"No matching mask found for {image_path.name}"
                )

            self.mask_paths.append(mask_path)

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No JPEG images found in {self.image_dir}"
            )

        assert len(self.image_paths) == len(self.mask_paths)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]
        mask_path = self.mask_paths[index]

        # MRI image: grayscale, shape H x W.
        image = np.array(
            Image.open(image_path).convert("L")
        )

        # Segmentation mask: grayscale.
        mask = np.array(
            Image.open(mask_path).convert("L")
        )

        if image.shape != mask.shape:
            raise ValueError(
                f"Image/mask size mismatch: "
                f"{image_path.name}: {image.shape}, "
                f"{mask_path.name}: {mask.shape}"
            )

        # Convert mask to binary.
        mask = (mask > 127).astype(np.float32)

        if self.transform is not None:
            transformed = self.transform(
                image=image,
                mask=mask
            )

            image = transformed["image"]
            mask = transformed["mask"]

        # Normalize image to [0, 1].
        image = image.float() / 255.0

        # Output shapes: [1, H, W].
        if image.ndim == 2:
            image = image.unsqueeze(0)

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        return image, mask.float()


# ============================================================
# 3. Data augmentation
# ============================================================

def get_train_transform():

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.10,
            rotate_limit=15,
            p=0.5
        ),
        A.GaussNoise(p=0.2),
        A.Normalize(
            mean=(0.0,),
            std=(1.0,),
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def get_val_transform():

    return A.Compose([
        A.Normalize(
            mean=(0.0,),
            std=(1.0,),
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


# ============================================================
# 4. Lightweight convolution blocks
# ============================================================

class DSConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            # Depthwise convolution.
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False
            ),

            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),

            # Pointwise convolution.
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class DoubleDSConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(
            DSConv(in_channels, out_channels),
            DSConv(out_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)


# ============================================================
# 5. Custom lightweight U-Net
# ============================================================

class MyCustomModel(nn.Module):

    def __init__(self, base_channels=16):

        super().__init__()

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 6

        self.enc1 = DoubleDSConv(1, c1)
        self.enc2 = DoubleDSConv(c1, c2)
        self.enc3 = DoubleDSConv(c2, c3)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleDSConv(c3, c4)

        self.up3 = nn.ConvTranspose2d(
            c4, c3, kernel_size=2, stride=2
        )
        self.dec3 = DoubleDSConv(c3 + c3, c3)

        self.up2 = nn.ConvTranspose2d(
            c3, c2, kernel_size=2, stride=2
        )
        self.dec2 = DoubleDSConv(c2 + c2, c2)

        self.up1 = nn.ConvTranspose2d(
            c2, c1, kernel_size=2, stride=2
        )
        self.dec1 = DoubleDSConv(c1 + c1, c1)

        # Output logits: one channel for binary segmentation.
        self.output = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(self.pool(e1))

        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.output(d1)


# ============================================================
# 6. Dice + BCE loss
# ============================================================

def dice_loss(logits, targets, smooth=1.0):

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.flatten(start_dim=1)
    targets = targets.flatten(start_dim=1)

    intersection = (probabilities * targets).sum(dim=1)

    denominator = (
        probabilities.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return 1.0 - dice.mean()


def combined_loss(logits, targets):

    bce = F.binary_cross_entropy_with_logits(
        logits, targets
    )

    dice = dice_loss(logits, targets)

    return 0.5 * bce + 0.5 * dice


# ============================================================
# 7. IoU metric
# ============================================================

@torch.no_grad()
def calculate_iou(logits, targets):

    predictions = torch.sigmoid(logits) > 0.5
    targets = targets > 0.5

    intersection = (predictions & targets).sum(
        dim=(1, 2, 3)
    )

    union = (predictions | targets).sum(
        dim=(1, 2, 3)
    )

    # Empty prediction and empty target: perfect agreement.
    iou = torch.where(
        union > 0,
        intersection.float() / union.float(),
        torch.ones_like(union, dtype=torch.float32)
    )

    return iou.mean().item()


# ============================================================
# 8. Training and validation
# ============================================================

def run_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    training=True
):

    model.train(training)

    total_loss = 0.0
    total_iou = 0.0
    total_samples = 0

    context = torch.enable_grad if training else torch.no_grad

    with context():

        progress = tqdm(
            loader,
            desc="Training" if training else "Validation"
        )

        for images, masks in progress:

            images = images.to(
                device, non_blocking=True
            )

            masks = masks.to(
                device, non_blocking=True
            )

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                enabled=(device.type == "cuda")
            ):

                logits = model(images)

                loss = combined_loss(logits, masks)

            if training:

                scaler.scale(loss).backward()

                scaler.step(optimizer)

                scaler.update()

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size

            total_iou += (
                calculate_iou(logits, masks) * batch_size
            )

            total_samples += batch_size

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

    return (
        total_loss / total_samples,
        total_iou / total_samples
    )


# ============================================================
# 9. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_images",
        type=str,
        required=True
    )

    parser.add_argument(
        "--train_masks",
        type=str,
        required=True
    )

    parser.add_argument(
        "--output_weight",
        type=str,
        required=True
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=40
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3
    )

    parser.add_argument(
        "--val_split",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--base_channels",
        type=int,
        default=16
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4
    )

    # Pass the arguments manually for Kaggle Notebooks
        # Pass the arguments manually for Kaggle Notebooks
    args = parser.parse_args(args=[
        "--train_images", "/kaggle/input/datasets/rudradityasinghnegi/train-images",
        "--train_masks", "/kaggle/input/datasets/rudradityasinghnegi/train-masks",
        "--output_weight", "/kaggle/working/best_checkpoint.pt",
        "--batch_size", "64"  # <-- ADD THIS LINE!
    ])

    set_seed(42)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not found. Enable GPU in Kaggle."
        )

    device = torch.device("cuda")

    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(0))

    # Dataset with training augmentation.
    full_dataset = BrainTumorDataset(
        args.train_images,
        args.train_masks,
        transform=None
    )

    val_size = int(
        len(full_dataset) * args.val_split
    )

    train_size = len(full_dataset) - val_size

    generator = torch.Generator().manual_seed(42)

    train_subset, val_subset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=generator
    )

    # Use separate dataset objects for train and validation
    # so that augmentation is applied only to training data.
    train_dataset = BrainTumorDataset(
        args.train_images,
        args.train_masks,
        transform=get_train_transform()
    )

    val_dataset = BrainTumorDataset(
        args.train_images,
        args.train_masks,
        transform=get_val_transform()
    )

    train_dataset = torch.utils.data.Subset(
        train_dataset,
        train_subset.indices
    )

    val_dataset = torch.utils.data.Subset(
        val_dataset,
        val_subset.indices
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    model = MyCustomModel(
        base_channels=args.base_channels
    ).to(device)

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", trainable_params)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True
    )

    output_path = Path(args.output_weight)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    best_iou = -1.0

    for epoch in range(args.epochs):

        print(
            f"\nEpoch {epoch + 1}/{args.epochs}"
        )

        train_loss, train_iou = run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            training=True
        )

        val_loss, val_iou = run_epoch(
            model,
            val_loader,
            optimizer,
            scaler,
            device,
            training=False
        )

        scheduler.step(val_iou)

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train IoU: {train_iou:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val IoU: {val_iou:.4f}"
        )

        # Save best checkpoint.
        if val_iou > best_iou:

            best_iou = val_iou

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_iou": best_iou,
                    "base_channels": args.base_channels
                },
                output_path
            )

            print(
                f"Saved best checkpoint: "
                f"IoU={best_iou:.4f}"
            )

    print("\nTraining completed.")
    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Checkpoint: {output_path}")


if __name__ == "__main__":
    main()