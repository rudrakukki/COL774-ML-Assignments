from __future__ import annotations

"""COL774 Part C trainer: conventional convolution U-Net with GroupNorm.

This is a separate experimental architecture, not a replacement for prior
checkpoints. It uses percentile normalization, stronger intensity augmentation,
and optional low-contrast oversampling. Third-party dependencies are restricted
to PyTorch, Pillow, NumPy, tqdm, and Albumentations.
"""

import argparse
import csv
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

try:
    import albumentations as A
except ImportError as exc:
    raise ImportError(
        "Albumentations is required by the assignment and this training script."
    ) from exc

IMAGE_SIZE = 512
SEED_DEFAULT = 42
VAL_FRACTION = 0.10
NORMALIZATION_NAME = "per-image percentile clipping p1..p99.5"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Inputs always have a fixed shape; benchmarking usually improves CNN speed.
    # This trades strict bitwise reproducibility for throughput.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))
    except RuntimeError:
        pass


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def sample_id(path: Path) -> int | None:
    import re
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match else None


def scan_files(folder: Path) -> Dict[int, Path]:
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    if not folder.exists():
        raise FileNotFoundError(f"Directory does not exist: {folder}")
    result: Dict[int, Path] = {}
    for path in folder.rglob("*"):
        if (not path.is_file() or path.name.startswith("._")
                or path.suffix.lower() not in valid_ext):
            continue
        sid = sample_id(path)
        if sid is None:
            continue
        if sid in result:
            raise ValueError(f"Duplicate numeric ID {sid} in {folder}: {path}")
        result[sid] = path
    return result


def discover_pairs(image_dir: Path, mask_dir: Path) -> List[Tuple[Path, Path]]:
    image_map = scan_files(image_dir)
    mask_map = scan_files(mask_dir)
    common = sorted(set(image_map) & set(mask_map))
    print(
        f"Images: {len(image_map)} | masks: {len(mask_map)} | "
        f"matched pairs: {len(common)}"
    )
    missing_masks = sorted(set(image_map) - set(mask_map))
    missing_images = sorted(set(mask_map) - set(image_map))
    if missing_masks:
        print(f"Warning: images missing masks: {len(missing_masks)}")
    if missing_images:
        print(f"Warning: masks missing images: {len(missing_images)}")
    if not common:
        raise RuntimeError(f"No matched pairs in {image_dir} and {mask_dir}")
    return [(image_map[i], mask_map[i]) for i in common]


def normalize_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(arr, (1.0, 99.5))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-6:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo + 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = (np.clip(arr, lo, hi) - lo) / (hi - lo)
    return np.round(arr * 255.0).astype(np.uint8)


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("L")
        if im.size != (IMAGE_SIZE, IMAGE_SIZE):
            im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        raw = np.asarray(im, dtype=np.uint8)
    return normalize_image(raw)


def load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("L")
        if im.size != (IMAGE_SIZE, IMAGE_SIZE):
            im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
        mask = np.asarray(im, dtype=np.uint8)
    return (mask > 127).astype(np.uint8) * 255


def preload_pairs(pairs: List[Tuple[Path, Path]]):
    """Cache normalized uint8 images and binary masks once for all epochs."""
    n = len(pairs)
    images = np.empty((n, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    masks = np.empty((n, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    raw_stds = np.empty(n, dtype=np.float32)
    names = []

    for i, (image_path, mask_path) in enumerate(tqdm(pairs, desc="Preloading normalized images and masks")):
        with Image.open(image_path) as im:
            im = im.convert("L")
            if im.size != (IMAGE_SIZE, IMAGE_SIZE):
                im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            raw = np.asarray(im, dtype=np.uint8)
        raw_stds[i] = float(raw.std(dtype=np.float64))
        images[i] = normalize_image(raw)

        with Image.open(mask_path) as im:
            im = im.convert("L")
            if im.size != (IMAGE_SIZE, IMAGE_SIZE):
                im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
            mask = np.asarray(im, dtype=np.uint8)
        masks[i] = (mask > 127).astype(np.uint8) * 255
        names.append(image_path.name)

    cache_gib = (images.nbytes + masks.nbytes) / (1024**3)
    print(f"Preload complete: {n} pairs cached in RAM (~{cache_gib:.2f} GiB, uint8).")
    return images, masks, raw_stds, names


class CachedMRITrainDataset(Dataset):
    """Uses shared, preloaded arrays; only augmentation/conversion repeats per epoch."""
    def __init__(self, images, masks, names, indices, augment: bool):
        self.images = images
        self.masks = masks
        self.names = names
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = None
        if augment:
            # Removed the expensive arbitrary affine warp; spatial flips/90-degree
            # rotations and intensity augmentation retain useful diversity.
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.18, contrast_limit=0.30, p=0.65
                ),
                A.RandomGamma(gamma_limit=(65, 135), p=0.50),
            ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        idx = int(self.indices[item])
        image = self.images[idx]
        mask = self.masks[idx]
        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]
        # Return uint8 to minimize CPU-to-GPU transfer; conversion happens on GPU.
        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)
        return torch.from_numpy(image), torch.from_numpy(mask), self.names[idx]


class MRITrainDataset(Dataset):
    """Compatibility dataset for evaluation script imports."""
    def __init__(self, pairs: List[Tuple[Path, Path]], augment: bool = False):
        self.pairs = pairs
        self.augment = augment
        self.transform = None
        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.30, p=0.65),
                A.RandomGamma(gamma_limit=(65, 135), p=0.50),
            ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]
        image = load_image(image_path)
        mask = load_mask(mask_path)
        if self.transform is not None:
            result = self.transform(image=image, mask=mask)
            image, mask = result["image"], result["mask"]
        image = np.asarray(image, dtype=np.float32) / 255.0
        mask = (np.asarray(mask) > 127).astype(np.float32)
        return (torch.from_numpy(image.copy()).unsqueeze(0),
                torch.from_numpy(mask.copy()).unsqueeze(0), image_path.name)


class DiskUint8TrainingDataset(Dataset):
    """Memory-saving fallback that still returns uint8 HxW tensors."""
    def __init__(self, pairs: List[Tuple[Path, Path]], augment: bool = False):
        self.pairs = pairs
        self.transform = None
        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.30, p=0.65),
                A.RandomGamma(gamma_limit=(65, 135), p=0.50),
            ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]
        image = load_image(image_path)
        mask = load_mask(mask_path)
        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]
        return (torch.from_numpy(np.ascontiguousarray(image)),
                torch.from_numpy(np.ascontiguousarray(mask)), image_path.name)


def _group_count(channels: int) -> int:
    """Choose the largest small GroupNorm group count that divides channels."""
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    """Two conventional 3x3 convolutions with GroupNorm and SiLU."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MyCustomModel(nn.Module):
    """Compact U-Net with conventional convolutions and GroupNorm.

    base_channels=10 gives 153,171 trainable parameters. This is intentionally
    a moderate capacity increase over the former depthwise-separable model.
    """
    def __init__(self, base_channels: int = 10):
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(1, c)
        self.enc2 = ConvBlock(c, 2 * c)
        self.enc3 = ConvBlock(2 * c, 4 * c)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(4 * c, 6 * c)
        self.up3 = nn.ConvTranspose2d(6 * c, 4 * c, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(8 * c, 4 * c)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(4 * c, 2 * c)
        self.up1 = nn.ConvTranspose2d(2 * c, c, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(2 * c, c)
        self.output = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


def count_parameters(model: nn.Module) -> int:
    core = model.module if isinstance(model, nn.DataParallel) else model
    return sum(p.numel() for p in core.parameters() if p.requires_grad)


def tversky_loss(logits, targets, alpha=0.3, beta=0.7, smooth=1.0):
    probs = torch.sigmoid(logits.float())
    targets = targets.float()
    dims = (1, 2, 3)
    tp = (probs * targets).sum(dim=dims)
    fp = (probs * (1.0 - targets)).sum(dim=dims)
    fn = ((1.0 - probs) * targets).sum(dim=dims)
    score = (tp + smooth) / (tp + alpha*fp + beta*fn + smooth)
    return (1.0 - score).mean()


def combined_loss(logits, targets, pos_weight, alpha=0.3, beta=0.7):
    logits32 = logits.float()
    targets32 = targets.float()
    bce = F.binary_cross_entropy_with_logits(
        logits32, targets32, pos_weight=pos_weight
    )
    tv = tversky_loss(logits32, targets32, alpha=alpha, beta=beta)
    return 0.3*bce + 0.7*tv


def batch_iou_sum_tensor(probs, targets, threshold: float):
    pred = probs >= threshold
    truth = targets >= 0.5
    dims = (1, 2, 3)
    inter = (pred & truth).sum(dim=dims).float()
    union = (pred | truth).sum(dim=dims).float()
    ious = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union))
    return ious.sum()


def to_device_batch(images_u8, masks_u8, device):
    images = images_u8.to(device, non_blocking=True).unsqueeze(1)
    masks_u8 = masks_u8.to(device, non_blocking=True).unsqueeze(1)
    images = images.float().div_(255.0).contiguous(memory_format=torch.channels_last)
    masks = (masks_u8 > 127).float()
    return images, masks


def autocast_context(device, amp_enabled):
    return torch.autocast(device_type="cuda", dtype=torch.float16,
                          enabled=amp_enabled and device.type == "cuda")


def evaluate_epoch(model, loader, device, amp_enabled, pos_weight, alpha, beta):
    model.eval()
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    iou50_sum = torch.zeros((), device=device, dtype=torch.float32)
    iou90_sum = torch.zeros((), device=device, dtype=torch.float32)
    count = 0
    with torch.inference_mode():
        for images_u8, masks_u8, _ in loader:
            images, masks = to_device_batch(images_u8, masks_u8, device)
            with autocast_context(device, amp_enabled):
                logits = model(images)
            loss = combined_loss(logits, masks, pos_weight, alpha=alpha, beta=beta)
            probs = torch.sigmoid(logits.float())
            b = images.shape[0]
            loss_sum += loss.detach() * b
            iou50_sum += batch_iou_sum_tensor(probs, masks, 0.50)
            iou90_sum += batch_iou_sum_tensor(probs, masks, 0.90)
            count += b
    denom = max(count, 1)
    return {
        "loss": float((loss_sum / denom).item()),
        "iou50": float((iou50_sum / denom).item()),
        "iou90": float((iou90_sum / denom).item()),
    }


def predict_tta_probs(model, images):
    """Eight orientations: four 90-degree rotations with/without H-flip."""
    total = None
    for k in range(4):
        rotated = torch.rot90(images, k, dims=(-2, -1))
        for flipped in (False, True):
            transformed = torch.flip(rotated, dims=(-1,)) if flipped else rotated
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=images.is_cuda):
                p = torch.sigmoid(model(transformed)).float()
            if flipped:
                p = torch.flip(p, dims=(-1,))
            p = torch.rot90(p, -k, dims=(-2, -1))
            total = p if total is None else total + p
    return total / 8.0


def choose_tta_threshold(model, loader, device, thresholds):
    sums = {t: torch.zeros((), device=device, dtype=torch.float32) for t in thresholds}
    count = 0
    model.eval()
    with torch.inference_mode():
        for images_u8, masks_u8, _ in tqdm(loader, desc="Final validation TTA threshold sweep"):
            images, masks = to_device_batch(images_u8, masks_u8, device)
            probs = predict_tta_probs(model, images)
            b = images.shape[0]
            count += b
            for threshold in thresholds:
                sums[threshold] += batch_iou_sum_tensor(probs, masks, threshold)
    means = {t: float((sums[t] / max(count, 1)).item()) for t in thresholds}
    best_t = max(means, key=means.get)
    return best_t, means


def parse_args():
    parser = argparse.ArgumentParser(description="COL774 Part C conventional-convolution GroupNorm trainer")
    parser.add_argument("--train_images", type=Path, required=True)
    parser.add_argument("--train_masks", type=Path, required=True)
    parser.add_argument("--output_weight", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", "--lr", dest="learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--base_channels", type=int, default=10)
    parser.add_argument("--positive_weight", type=float, default=3.0)
    parser.add_argument("--tversky_alpha", type=float, default=0.3)
    parser.add_argument("--tversky_beta", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=3)
    parser.add_argument("--early_stopping_patience", type=int, default=16)
    parser.add_argument("--low_contrast_boost", type=float, default=1.5)
    parser.add_argument("--max_minutes", type=float, default=105.0,
                        help="Stop after a completed epoch once this training time is reached; 0 disables the cap.")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--data_parallel", action="store_true", help="Opt into DataParallel when 2+ GPUs are visible; single GPU is default after throughput benchmarking.")
    parser.add_argument("--no_cache", action="store_true",
                        help="Read and normalize images from disk each time; slower and saves RAM.")
    return parser.parse_args()


def build_loader(dataset, args, device, shuffle=False, sampler=None, generator=None):
    kwargs = dict(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=seed_worker,
        generator=generator,
    )
    if args.num_workers > 0:
        kwargs["prefetch_factor"] = max(2, args.prefetch_factor)
    return DataLoader(**kwargs)


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.base_channels < 1:
        raise ValueError("epochs, batch_size and base_channels must be positive")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda") and not args.no_amp
    print(f"Device: {device}; AMP: {amp_enabled}")
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    if gpu_count:
        print("GPU(s):", ", ".join(torch.cuda.get_device_name(i) for i in range(gpu_count)))

    pairs = discover_pairs(args.train_images, args.train_masks)
    n_val = max(1, int(round(len(pairs) * VAL_FRACTION)))
    indices = np.arange(len(pairs))
    np.random.default_rng(args.seed).shuffle(indices)
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    print(f"Train samples: {len(train_indices)}; validation samples: {len(val_indices)}")

    if not args.no_cache:
        cache_start = time.time()
        images_cache, masks_cache, raw_stds, names = preload_pairs(pairs)
        train_ds = CachedMRITrainDataset(images_cache, masks_cache, names, train_indices, augment=True)
        val_ds = CachedMRITrainDataset(images_cache, masks_cache, names, val_indices, augment=False)
        print(f"RAM cache ready in {time.time() - cache_start:.1f}s.")
    else:
        train_pairs = [pairs[int(i)] for i in train_indices]
        val_pairs = [pairs[int(i)] for i in val_indices]
        train_ds = DiskUint8TrainingDataset(train_pairs, augment=True)
        val_ds = DiskUint8TrainingDataset(val_pairs, augment=False)
        raw_stds = np.empty(len(pairs), dtype=np.float32)
        for i, (ip, _) in enumerate(pairs):
            with Image.open(ip) as im:
                raw_stds[i] = np.asarray(im.convert("L"), dtype=np.float32).std()

    generator = torch.Generator().manual_seed(args.seed)
    sampler = None
    if args.low_contrast_boost > 1.0:
        train_stds = raw_stds[train_indices]
        cutoff = float(np.percentile(train_stds, 25.0))
        weights = np.where(train_stds <= cutoff, args.low_contrast_boost, 1.0)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights), replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
        print(f"Low-contrast sampling: lowest quartile (raw std <= {cutoff:.2f}) weighted x{args.low_contrast_boost:.2f}")
    else:
        print("Low-contrast oversampling disabled.")

    train_loader = build_loader(train_ds, args, device, shuffle=(sampler is None),
                                sampler=sampler, generator=generator)
    val_loader = build_loader(val_ds, args, device, shuffle=False)
    steps_per_epoch = len(train_loader)
    print(f"Batch size: {args.batch_size}; steps/epoch: {steps_per_epoch}; workers: {args.num_workers}")
    if gpu_count >= 2 and args.data_parallel:
        print("DataParallel requested. Benchmark throughput against default single-GPU mode before long runs.")

    core_model = MyCustomModel(base_channels=args.base_channels)
    n_params = count_parameters(core_model)
    core_model = core_model.to(device=device, memory_format=torch.channels_last)
    if device.type == "cuda" and gpu_count >= 2 and args.data_parallel and args.batch_size >= gpu_count:
        model = nn.DataParallel(core_model, device_ids=list(range(gpu_count)))
        print(f"DataParallel enabled on {gpu_count} GPUs")
    else:
        model = core_model
        print("Using one GPU/model replica (default; pass --data_parallel only if benchmarked faster)")
    print(f"Trainable parameters: {n_params:,}; base_channels={args.base_channels}")
    print(f"Training with {NORMALIZATION_NAME}; weighted BCE + Tversky")

    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
            fused=(device.type == "cuda")
        )
    except (TypeError, RuntimeError):
        # Compatibility fallback for builds without fused AdamW support.
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=2e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    pos_weight = torch.tensor([args.positive_weight], dtype=torch.float32, device=device)

    out_weight = args.output_weight
    out_weight.parent.mkdir(parents=True, exist_ok=True)
    out_dir = out_weight.parent
    history_path = out_dir / "training_history.csv"
    best_iou, best_epoch = -1.0, 0
    epochs_without_improvement = 0
    overall_start = time.time()
    epoch_times = []
    fields = ["epoch", "train_loss", "train_iou_050", "val_loss", "val_iou_050",
              "val_iou_090", "learning_rate", "epoch_seconds", "elapsed_minutes"]

    with history_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            model.train()
            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            train_iou_sum = torch.zeros((), device=device, dtype=torch.float32)
            image_count = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs:03d}",
                        leave=False, mininterval=2.0)
            for images_u8, masks_u8, _ in pbar:
                images, masks = to_device_batch(images_u8, masks_u8, device)
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, amp_enabled):
                    logits = model(images)
                loss = combined_loss(
                    logits, masks, pos_weight,
                    alpha=args.tversky_alpha, beta=args.tversky_beta
                )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, foreach=True)
                scaler.step(optimizer)
                scaler.update()

                b = images.shape[0]
                loss_sum += loss.detach() * b
                train_iou_sum += batch_iou_sum_tensor(torch.sigmoid(logits.detach().float()), masks, 0.50)
                image_count += b
                # Deliberately no per-batch loss.item()/postfix: that forces CUDA sync.

            denom = max(image_count, 1)
            train_loss = float((loss_sum / denom).item())
            train_iou = float((train_iou_sum / denom).item())
            metrics = evaluate_epoch(
                model, val_loader, device, amp_enabled, pos_weight,
                args.tversky_alpha, args.tversky_beta
            )
            scheduler.step(metrics["iou90"])
            lr_now = float(optimizer.param_groups[0]["lr"])
            epoch_seconds = time.time() - epoch_start
            epoch_times.append(epoch_seconds)
            elapsed = time.time() - overall_start
            if len(epoch_times) >= 2:
                avg_epoch = sum(epoch_times) / len(epoch_times)
                eta_min = max(0.0, (args.epochs - epoch) * avg_epoch / 60.0)
            else:
                eta_min = max(0.0, (args.epochs - epoch) * epoch_seconds / 60.0)
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | train_loss={train_loss:.4f} "
                f"train_IoU@0.50={train_iou:.4f} | val_loss={metrics['loss']:.4f} "
                f"val_IoU@0.50={metrics['iou50']:.4f} val_IoU@0.90={metrics['iou90']:.4f} "
                f"lr={lr_now:.2e} | epoch={epoch_seconds:.1f}s | ETA={eta_min:.1f}min"
            )
            writer.writerow({
                "epoch": epoch, "train_loss": f"{train_loss:.6f}",
                "train_iou_050": f"{train_iou:.6f}", "val_loss": f"{metrics['loss']:.6f}",
                "val_iou_050": f"{metrics['iou50']:.6f}", "val_iou_090": f"{metrics['iou90']:.6f}",
                "learning_rate": f"{lr_now:.8g}", "epoch_seconds": f"{epoch_seconds:.2f}",
                "elapsed_minutes": f"{elapsed/60.0:.2f}",
            })
            csv_file.flush()

            core = model.module if isinstance(model, nn.DataParallel) else model
            improved = metrics["iou90"] > best_iou
            if improved:
                best_iou = metrics["iou90"]
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": core.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_iou": float(best_iou),
                "best_epoch": int(best_epoch),
                "base_channels": args.base_channels,
                "seed": args.seed,
                "architecture": "conventional_conv_groupnorm_v1",
                "loss": "0.3_weighted_BCE_0.7_Tversky",
                "positive_weight": args.positive_weight,
                "tversky_alpha": args.tversky_alpha,
                "tversky_beta": args.tversky_beta,
                "normalization": NORMALIZATION_NAME,
                "num_parameters": n_params,
                "threshold": 0.90,
                "train_batch_size": args.batch_size,
            }
            torch.save(checkpoint, out_dir / "latest_checkpoint.pt")
            if improved:
                torch.save(checkpoint, out_weight)
                print(f"  Saved best checkpoint (IoU@0.90={best_iou:.4f}): {out_weight}")
            if epoch % 10 == 0:
                torch.save(checkpoint, out_dir / f"checkpoint_epoch_{epoch:03d}.pt")

            # Budget guard: finish the epoch and save a checkpoint before stopping.
            if args.max_minutes > 0 and elapsed >= args.max_minutes * 60.0:
                print(f"Reached --max_minutes={args.max_minutes:.1f}; stopped after completed epoch {epoch}.")
                break
            if epochs_without_improvement >= args.early_stopping_patience:
                print(f"Early stopping after {epochs_without_improvement} epochs without improvement.")
                break

    # Threshold selection uses internal validation only; no public labels are used here.
    best_ckpt = torch.load(out_weight, map_location="cpu", weights_only=False)
    core_model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    model.eval()
    tta_thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    tta_threshold, tta_scores = choose_tta_threshold(model, val_loader, device, tta_thresholds)
    print("Validation TTA scores:", {f"{k:.2f}": round(v, 4) for k, v in tta_scores.items()})
    print(f"Validation-selected TTA threshold: {tta_threshold:.2f} (mean image IoU={tta_scores[tta_threshold]:.4f})")
    best_ckpt["tta_threshold"] = float(tta_threshold)
    best_ckpt["validation_tta_iou"] = float(tta_scores[tta_threshold])
    best_ckpt["best_epoch"] = int(best_epoch)
    best_ckpt["best_iou"] = float(best_iou)
    torch.save(best_ckpt, out_weight)

    elapsed_min = (time.time() - overall_start) / 60.0
    print("\nTRAINING COMPLETE")
    print(f"Best epoch by normal validation IoU@0.90: {best_epoch}")
    print(f"Best validation IoU@0.90: {best_iou:.4f}")
    print(f"Validation-selected TTA threshold: {tta_threshold:.2f}")
    print(f"Trainable parameters: {n_params:,}")
    print(f"Total elapsed time: {elapsed_min:.1f} minutes")
    print(f"Best checkpoint: {out_weight}")
    print(f"Latest checkpoint: {out_dir / 'latest_checkpoint.pt'}")
    print(f"Training history: {history_path}")
    print("Save/download the checkpoint before changing accelerators or restarting the Kaggle session.")


if __name__ == "__main__":
    main()
