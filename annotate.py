#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple


def load_coco(json_path: Path) -> Dict:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    required = ["images", "annotations", "categories"]
    for k in required:
        if k not in data:
            raise ValueError(f"{json_path} is not a valid COCO json, missing key: {k}")
    return data


def split_path_parts(file_name: str) -> Tuple[str, str]:
    """
    file_name 示例:
    Egensevej/Egensevej-1/cam1-00055.png
    返回:
    scene='Egensevej', sequence='Egensevej-1'
    """
    parts = file_name.replace("\\", "/").split("/")
    scene = parts[0] if len(parts) >= 1 else ""
    sequence = parts[1] if len(parts) >= 2 else ""
    return scene, sequence


def detect_scenes(coco_data: Dict) -> List[str]:
    scenes = set()
    for img in coco_data["images"]:
        scene, _ = split_path_parts(img.get("file_name", ""))
        if scene:
            scenes.add(scene)
    return sorted(scenes)


def filter_coco(
    coco_data: Dict,
    scene: str = None,
    sequence: str = None
) -> Dict:
    """
    scene: 例如 Egensevej
    sequence: 例如 Egensevej-1
    两者都给时，按 scene + sequence 精确过滤；
    只给 scene 时，导出该 scene 下所有序列。
    """
    selected_images = []

    for img in coco_data["images"]:
        img_scene, img_sequence = split_path_parts(img.get("file_name", ""))

        if scene and img_scene != scene:
            continue
        if sequence and img_sequence != sequence:
            continue

        selected_images.append(img)

    image_ids: Set[int] = {img["id"] for img in selected_images}
    selected_annotations = [
        ann for ann in coco_data["annotations"] if ann["image_id"] in image_ids
    ]

    out = {
        "images": selected_images,
        "annotations": selected_annotations,
        "categories": coco_data["categories"],
    }

    # COCO 可选字段透传（如 info/licenses）
    for optional_key in ("info", "licenses"):
        if optional_key in coco_data:
            out[optional_key] = coco_data[optional_key]

    return out


def dump_coco(data: Dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def export_one_pair(
    rgb_json: Path,
    thermal_json: Path,
    out_dir: Path,
    scene: str = None,
    sequence: str = None,
) -> None:
    rgb = load_coco(rgb_json)
    thermal = load_coco(thermal_json)

    rgb_sub = filter_coco(rgb, scene=scene, sequence=sequence)
    thermal_sub = filter_coco(thermal, scene=scene, sequence=sequence)

    # 输出命名
    if scene and sequence:
        prefix = f"{scene}-{sequence}"
    elif scene:
        prefix = scene
    elif sequence:
        prefix = sequence
    else:
        prefix = "all"

    rgb_out = out_dir / f"{prefix}-rgb.json"
    thermal_out = out_dir / f"{prefix}-thermal.json"

    dump_coco(rgb_sub, rgb_out)
    dump_coco(thermal_sub, thermal_out)

    print(f"[OK] {prefix}")
    print(f"  RGB     images={len(rgb_sub['images'])}, anns={len(rgb_sub['annotations'])}")
    print(f"  Thermal images={len(thermal_sub['images'])}, anns={len(thermal_sub['annotations'])}")
    print(f"  -> {rgb_out}")
    print(f"  -> {thermal_out}")


def main():
    parser = argparse.ArgumentParser(
        description="按场景/序列从 AAU RainSnow COCO 总标注导出子标注"
    )
    parser.add_argument("--rgb-json", required=True, type=Path, help="RGB COCO json 路径")
    parser.add_argument("--thermal-json", required=True, type=Path, help="Thermal COCO json 路径")
    parser.add_argument("--out-dir", default=Path("exports"), type=Path, help="导出目录")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scene", type=str, help="导出单个场景，如 Egensevej")
    mode.add_argument("--all-scenes", action="store_true", help="导出全部场景")
    mode.add_argument("--scene-seq", nargs=2, metavar=("SCENE", "SEQUENCE"),
                      help="导出单个场景+序列，如 Egensevej Egensevej-1")

    args = parser.parse_args()

    if args.scene:
        export_one_pair(
            rgb_json=args.rgb_json,
            thermal_json=args.thermal_json,
            out_dir=args.out_dir,
            scene=args.scene,
            sequence=None,
        )
        return

    if args.scene_seq:
        scene, sequence = args.scene_seq
        export_one_pair(
            rgb_json=args.rgb_json,
            thermal_json=args.thermal_json,
            out_dir=args.out_dir,
            scene=scene,
            sequence=sequence,
        )
        return

    if args.all_scenes:
        rgb = load_coco(args.rgb_json)
        scenes = detect_scenes(rgb)
        print(f"Detected scenes: {', '.join(scenes)}")
        for scene in scenes:
            export_one_pair(
                rgb_json=args.rgb_json,
                thermal_json=args.thermal_json,
                out_dir=args.out_dir,
                scene=scene,
                sequence=None,
            )
        return


if __name__ == "__main__":
    main()