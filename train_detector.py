import argparse
import json
import random
from pathlib import Path
import os
import yaml
import sys
import logging

from ultralytics import YOLO


# -----------------------------
# Logger（关键）
# -----------------------------
def setup_logger(log_file):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    fh = logging.FileHandler(log_file)
    fh.setFormatter(formatter)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


class LoggerWriter:
    def __init__(self, level):
        self.level = level

    def write(self, message):
        if message.strip():
            self.level(message.strip())

    def flush(self):
        pass


# -----------------------------
# COCO → YOLO（软链接）
# -----------------------------
def convert_coco_to_yolo(ann_file, output_dir, images_root, split_ids, split_name):
    with open(ann_file, "r") as f:
        data = json.load(f)

    images = {img["id"]: img for img in data["images"]}
    annotations = data["annotations"]

    out_img_dir = output_dir / "images" / split_name
    out_lbl_dir = output_dir / "labels" / split_name

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    ann_map = {}
    for ann in annotations:
        ann_map.setdefault(ann["image_id"], []).append(ann)

    missing, linked = 0, 0

    for img_id in split_ids:
        img = images[img_id]
        img_path = Path(images_root) / img["file_name"]

        # fallback
        if not img_path.exists():
            alt = Path(images_root) / Path(img["file_name"]).name
            if alt.exists():
                img_path = alt
            else:
                print(f"❌ Missing: {img_path}")
                missing += 1
                continue

        dst_img = out_img_dir / img_path.name

        # 软链接
        if not dst_img.exists():
            try:
                os.symlink(img_path.resolve(), dst_img)
            except Exception:
                import shutil
                shutil.copy(img_path, dst_img)

        linked += 1

        # label
        h, w = img["height"], img["width"]
        label_path = out_lbl_dir / (dst_img.stem + ".txt")

        with open(label_path, "w") as f:
            for ann in ann_map.get(img_id, []):
                cls = ann["category_id"] - 1
                x, y, bw, bh = ann["bbox"]

                xc = (x + bw / 2) / w
                yc = (y + bh / 2) / h
                bw /= w
                bh /= h

                f.write(f"{cls} {xc} {yc} {bw} {bh}\n")

    print(f"✅ Linked: {linked}, ❌ Missing: {missing}")


# -----------------------------
# Split
# -----------------------------
def split_dataset(ann_file, val_ratio=0.2, seed=42):
    with open(ann_file, "r") as f:
        data = json.load(f)

    ids = [img["id"] for img in data["images"]]
    random.Random(seed).shuffle(ids)

    split = int(len(ids) * (1 - val_ratio))
    return ids[:split], ids[split:]


# -----------------------------
# YAML
# -----------------------------
def create_yaml(output_dir):
    names = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
             "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
             "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
             "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
             "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
             "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
             "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake",
             "chair","couch","potted plant","bed","dining table","toilet","tv","laptop",
             "mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink",
             "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]

    yaml_path = output_dir / "data.yaml"

    with open(yaml_path, "w") as f:
        yaml.dump({
            "path": str(output_dir),
            "train": "images/train",
            "val": "images/val",
            "names": {i: n for i, n in enumerate(names)}
        }, f)

    return yaml_path


# -----------------------------
# Train
# -----------------------------
def train(args):

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ⭐ 日志初始化
    log_file = output_dir / "train.log"
    logger = setup_logger(log_file)

    sys.stdout = LoggerWriter(logger.info)
    sys.stderr = LoggerWriter(logger.error)

    print("🚀 Training started...")

    # split
    train_ids, val_ids = split_dataset(args.ann_file)

    # convert
    convert_coco_to_yolo(args.ann_file, output_dir, args.data_root, train_ids, "train")
    convert_coco_to_yolo(args.ann_file, output_dir, args.data_root, val_ids, "val")

    # check
    train_dir = output_dir / "images/train"
    if len(list(train_dir.glob("*"))) == 0:
        raise RuntimeError("❌ No images found. Check data-root!")

    # yaml
    yaml_path = create_yaml(output_dir)

    # train
    model = YOLO(args.model)

    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device="cpu",
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        save=True,
        save_period=-1,
        verbose=True,
        plots=True
    )

    # metrics
    metrics = results.results_dict
    print("\n📊 mAP50:", metrics.get("metrics/mAP50(B)"))
    print("📊 mAP50-95:", metrics.get("metrics/mAP50-95(B)"))

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n✅ Training completed")
    print(f"📦 last.pt → {output_dir}/weights/last.pt")
    print(f"🏆 best.pt → {output_dir}/weights/best.pt")
    print(f"📝 log → {log_file}")


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--ann-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default="runs/detector")

    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)

    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)