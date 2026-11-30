from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader

from train import MyCustomModel, normalize_image, IMAGE_SIZE, predict_tta_probs


def sample_id(path: Path) -> int | None:
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match else None


def scan_files(folder: Path) -> Dict[int, Path]:
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    result: Dict[int, Path] = {}
    if not folder.exists():
        raise FileNotFoundError(f"Directory does not exist: {folder}")
    for p in folder.rglob("*"):
        if not p.is_file() or p.name.startswith("._") or p.suffix.lower() not in valid_ext:
            continue
        sid = sample_id(p)
        if sid is not None:
            if sid in result:
                raise ValueError(f"Duplicate ID {sid} in {folder}")
            result[sid] = p
    return result


class ImageOnlyDataset(Dataset):
    def __init__(self, paths: List[Path]):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as im:
            im = im.convert("L")
            if im.size != (IMAGE_SIZE, IMAGE_SIZE):
                im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            image = np.asarray(im, dtype=np.uint8)
        image = normalize_image(image).astype(np.float32) / 255.0
        return torch.from_numpy(image.copy()).unsqueeze(0), path.name


def parse_args():
    parser = argparse.ArgumentParser(description="Generate segmentation masks with the GroupNorm model for COL774 Part C")
    parser.add_argument("--test_images", type=Path, required=True)
    parser.add_argument("--test_masks", type=Path, required=True,
                        help="Mask folder used to preserve exact output names; labels are not read.")
    parser.add_argument("--model_weight", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override saved validation-selected TTA threshold.")
    parser.add_argument("--no_tta", action="store_true", help="Use normal inference instead of 8-view TTA.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if not args.model_weight.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.model_weight}")

    checkpoint = torch.load(args.model_weight, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    base_channels = int(checkpoint.get("base_channels", 16))
    model = MyCustomModel(base_channels=base_channels)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    threshold = float(args.threshold if args.threshold is not None else checkpoint.get("tta_threshold", 0.50))
    use_tta = not args.no_tta
    print(f"Loaded: {args.model_weight}")
    print(f"Parameters: {n_params:,}; threshold={threshold:.3f}; TTA={use_tta}")

    images = scan_files(args.test_images)
    masks = scan_files(args.test_masks)
    common = sorted(set(images) & set(masks))
    if not common:
        raise RuntimeError("No image/mask IDs matched. The official test_masks argument is used to name outputs.")
    if set(images) != set(masks):
        print(f"Warning: image IDs={len(images)}, mask IDs={len(masks)}, matched={len(common)}")
    print(f"Matched image/mask pairs: {len(common)}")

    image_paths = [images[i] for i in common]
    mask_paths = {i: masks[i] for i in common}
    loader = DataLoader(
        ImageOnlyDataset(image_paths), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    args.output_path.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for batch, names in tqdm(loader, desc="Predict masks"):
            batch = batch.to(device, non_blocking=True)
            if use_tta:
                probs = predict_tta_probs(model, batch)
            else:
                probs = torch.sigmoid(model(batch).float())
            predicted = (probs[:, 0] >= threshold).cpu().numpy().astype(np.uint8) * 255
            for j, name in enumerate(names):
                sid = sample_id(Path(name))
                output_name = mask_paths[sid].name
                out = Image.fromarray(predicted[j], mode="L")
                if out.size != (IMAGE_SIZE, IMAGE_SIZE):
                    out = out.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
                out.save(args.output_path / output_name)

    print(f"Saved {len(common)} predicted masks to: {args.output_path}")
    print("Mask filenames match the provided test-mask filenames; values are 0 or 255.")


if __name__ == "__main__":
    main()
