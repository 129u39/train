import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class AauRainSnowCocoDataset(Dataset):
    def __init__(self, root_dir: Path, ann_file: Path, image_ids: Optional[List[int]] = None):
        self.root_dir = Path(root_dir)
        self.coco = COCO(str(ann_file))
        self.ids = image_ids if image_ids is not None else list(self.coco.imgs.keys())

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        image_id = self.ids[idx]
        img_info = self.coco.loadImgs([image_id])[0]
        image_path = self.root_dir / img_info["file_name"]

        image = Image.open(image_path).convert("RGB")
        image_tensor = torch.as_tensor(
            torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
            .view(image.size[1], image.size[0], 3)
            .numpy(),
            dtype=torch.float32,
        ).permute(2, 0, 1) / 255.0

        ann_ids = self.coco.getAnnIds(imgIds=[image_id])
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(int(ann["category_id"]))
            areas.append(float(ann.get("area", w * h)))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            areas = torch.tensor(areas, dtype=torch.float32)
            iscrowd = torch.tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": areas,
            "iscrowd": iscrowd,
        }

        return image_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def get_scene_from_filename(file_name: str) -> str:
    return file_name.replace("\\", "/").split("/")[0]


def split_image_ids_by_scene(ann_file: Path, val_scene: Optional[str], val_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    with open(ann_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    image_items = data["images"]
    if val_scene:
        train_ids = [img["id"] for img in image_items if get_scene_from_filename(img["file_name"]) != val_scene]
        val_ids = [img["id"] for img in image_items if get_scene_from_filename(img["file_name"]) == val_scene]
    else:
        all_ids = [img["id"] for img in image_items]
        rng = random.Random(seed)
        rng.shuffle(all_ids)
        split_idx = int(len(all_ids) * (1.0 - val_ratio))
        train_ids = all_ids[:split_idx]
        val_ids = all_ids[split_idx:]

    if len(val_ids) == 0:
        raise ValueError("Validation split is empty. Use --val-scene or adjust --val-ratio.")

    return train_ids, val_ids


def build_model(num_classes: int) -> torch.nn.Module:
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def evaluate_loss(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.train()
    total = 0.0
    count = 0
    with torch.no_grad():
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            total += float(loss.item())
            count += 1
    return total / max(count, 1)


def load_local_weights(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler._LRScheduler,
    args,
    device: torch.device,
) -> Tuple[int, float]:
    start_epoch = 1
    best_val = float("inf")

    if not args.weights_path:
        return start_epoch, best_val

    weights_path = Path(args.weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    checkpoint = torch.load(weights_path, map_location=device)
    model_state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(model_state, strict=args.strict_load)
    print(f"Loaded model weights from: {weights_path}")

    if args.resume and isinstance(checkpoint, dict):
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            print("Loaded optimizer state.")
        if "epoch" in checkpoint:
            start_epoch = int(checkpoint["epoch"]) + 1
        if "val_loss" in checkpoint:
            best_val = float(checkpoint["val_loss"])
        if "lr_scheduler" in checkpoint:
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
            print("Loaded lr scheduler state.")
        print(f"Resume enabled. Training will continue from epoch {start_epoch}.")

    return start_epoch, best_val


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    train_ids, val_ids = split_image_ids_by_scene(args.ann_file, args.val_scene, args.val_ratio, args.seed)
    print(f"Train images: {len(train_ids)} | Val images: {len(val_ids)}")

    train_ds = AauRainSnowCocoDataset(args.data_root, args.ann_file, train_ids)
    val_ds = AauRainSnowCocoDataset(args.data_root, args.ann_file, val_ids)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    # COCO category ids in this dataset follow standard 1..80 mapping.
    num_classes = 81  # 80 classes + background
    model = build_model(num_classes).to(device)

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=0.9,
        weight_decay=0.0005,
    )
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=0.1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start_epoch, best_val = load_local_weights(model, optimizer, lr_scheduler, args, device)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0

        for step, (images, targets) in enumerate(train_loader, start=1):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running += float(loss.item())

            if step % args.log_interval == 0:
                print(f"Epoch {epoch}/{args.epochs} Step {step}/{len(train_loader)} Loss {loss.item():.4f}")

        train_loss = running / max(len(train_loader), 1)
        val_loss = evaluate_loss(model, val_loader, device)

        print(f"Epoch {epoch} done | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "args": vars(args),
        }
        torch.save(ckpt, output_dir / f"checkpoint_epoch_{epoch}.pth")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, output_dir / "best_model.pth")
            print(f"Saved best model with val_loss={best_val:.4f}")

        lr_scheduler.step()

    print("Training finished.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Faster R-CNN on AAU RainSnow COCO annotations")
    parser.add_argument("--data-root", type=Path, default=Path("."), help="Dataset root directory")
    parser.add_argument("--ann-file", type=Path, default=Path("aauRainSnow-rgb.json"), help="COCO annotation file")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/fasterrcnn"), help="Output checkpoint directory")

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--lr-step", type=int, default=5)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--weights-path", type=Path, default=None, help="Local checkpoint/weights file path")
    parser.add_argument("--resume", action="store_true", help="Resume optimizer/lr scheduler/epoch from checkpoint")
    parser.add_argument("--strict-load", action="store_true", help="Use strict=True when loading model state_dict")

    parser.add_argument("--val-scene", type=str, default=None, help="Use one scene as validation set, e.g. Hadsundvej")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Random validation ratio if --val-scene is not set")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train(args)
