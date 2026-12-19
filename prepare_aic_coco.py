#!/usr/bin/env python3
"""Convert the audited AIC YOLO manifests to deterministic COCO annotations.

The image paths are stored as absolute filenames so the annotations can be
consumed by MMDetection without copying image bytes. Repeated manifest rows are
kept as distinct COCO image ids, preserving the exact long-tail exposure used
by the YOLO and RF-DETR balanced branches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image

NAMES = ('person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car', 'ball', 'light', 'garbage_can', 'uav', 'tricycle')


ROOT = Path(__file__).resolve().parent
DEFAULT_LABELS = ROOT / "data/labels_clean"
DEFAULT_MANIFESTS = {
    "train": ROOT / "data/aic2026_rgb_grouped/train.txt",
    "val": ROOT / "data/aic2026_rgb_grouped/val.txt",
    "train_balanced": ROOT / "data/aic2026_rgb_grouped/train_balanced_t300_r8.txt",
    "all": ROOT / "data/aic2026_rgb_all/train.txt",
    "all_balanced": ROOT / "data/aic2026_rgb_all/train_balanced_t375_r8.txt",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected five fields")
        class_value, cx, cy, width, height = map(float, fields)
        class_id = int(class_value)
        if class_value != class_id or not 0 <= class_id < len(NAMES):
            raise ValueError(f"{path}:{line_number}: invalid class {class_value}")
        values = (cx, cy, width, height)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{path}:{line_number}: non-finite box")
        if width <= 0 or height <= 0:
            raise ValueError(f"{path}:{line_number}: non-positive box")
        rows.append((class_id, cx, cy, width, height))
    return rows


def convert_manifest(manifest: Path, labels: Path) -> tuple[dict, dict]:
    paths = [
        Path(line).expanduser().resolve()
        for line in manifest.read_text().splitlines()
        if line.strip()
    ]
    if not paths:
        raise ValueError(f"empty image manifest: {manifest}")
    images = []
    annotations = []
    counts: Counter[int] = Counter()
    clipped = 0
    annotation_id = 1
    for image_id, image_path in enumerate(paths, 1):
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as image:
            image_width, image_height = image.size
        images.append(
            {
                "id": image_id,
                "file_name": str(image_path),
                "width": image_width,
                "height": image_height,
            }
        )
        label_path = labels / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(label_path)
        for class_id, cx, cy, width, height in parse_label(label_path):
            left = max(0.0, (cx - width / 2) * image_width)
            top = max(0.0, (cy - height / 2) * image_height)
            right = min(float(image_width), (cx + width / 2) * image_width)
            bottom = min(float(image_height), (cy + height / 2) * image_height)
            box_width, box_height = right - left, bottom - top
            if box_width <= 0 or box_height <= 0:
                raise ValueError(f"{label_path}: box lies outside the image")
            original_width, original_height = width * image_width, height * image_height
            if not math.isclose(box_width, original_width, abs_tol=1e-5) or not math.isclose(
                box_height, original_height, abs_tol=1e-5
            ):
                clipped += 1
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": class_id + 1,
                    "bbox": [left, top, box_width, box_height],
                    "area": box_width * box_height,
                    "iscrowd": 0,
                }
            )
            counts[class_id] += 1
            annotation_id += 1
    coco = {
        "info": {"description": "AIC2026 audited manifest conversion", "version": "1.0"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": index + 1, "name": name, "supercategory": "object"}
            for index, name in enumerate(NAMES)
        ],
    }
    report = {
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "entries": len(paths),
        "unique_paths": len(set(paths)),
        "annotations": len(annotations),
        "class_counts": [counts[index] for index in range(len(NAMES))],
        "clipped_boxes": clipped,
    }
    return coco, report


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    temporary.replace(path)


def make_smoke_subset(coco: dict) -> tuple[dict, dict]:
    """Select one annotation-dense image for a real GPU training smoke test."""
    annotations_by_image: dict[int, list[dict]] = {}
    for annotation in coco["annotations"]:
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)
    image = max(
        coco["images"],
        key=lambda row: (
            len(annotations_by_image.get(row["id"], [])),
            row["width"] * row["height"],
            -row["id"],
        ),
    )
    annotations = []
    for annotation_id, source in enumerate(
        annotations_by_image.get(image["id"], []), 1
    ):
        annotation = dict(source)
        annotation["id"] = annotation_id
        annotation["image_id"] = 1
        annotations.append(annotation)
    smoke_image = dict(image)
    smoke_image["id"] = 1
    smoke = {
        "info": {
            "description": "AIC2026 Co-DINO dense-image smoke subset",
            "version": "1.0",
        },
        "licenses": list(coco.get("licenses", [])),
        "images": [smoke_image],
        "annotations": annotations,
        "categories": list(coco["categories"]),
    }
    report = {
        "source_image_id": image["id"],
        "file_name": image["file_name"],
        "width": image["width"],
        "height": image["height"],
        "annotations": len(annotations),
    }
    return smoke, report


def make_smoke_sequence(coco: dict, sample_count: int = 320) -> tuple[dict, dict]:
    """Build a deterministic multi-update smoke set from unique images.

    A one-image smoke test only proves that the first backward pass works.  The
    Co-DINO optimizer accumulates 16 micro-batches, so 320 images exercise 20
    real optimizer updates and catch delayed mixed-precision failures.
    """
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    unique_images = []
    seen_files = set()
    for image in coco["images"]:
        if image["file_name"] in seen_files:
            continue
        seen_files.add(image["file_name"])
        unique_images.append(image)
        if len(unique_images) == sample_count:
            break
    if len(unique_images) != sample_count:
        raise ValueError(
            f"need {sample_count} unique smoke images, found {len(unique_images)}"
        )

    new_image_ids = {image["id"]: index for index, image in enumerate(unique_images, 1)}
    images = []
    for image in unique_images:
        copied = dict(image)
        copied["id"] = new_image_ids[image["id"]]
        images.append(copied)
    annotations = []
    class_counts: Counter[int] = Counter()
    for source in coco["annotations"]:
        if source["image_id"] not in new_image_ids:
            continue
        annotation = dict(source)
        annotation["id"] = len(annotations) + 1
        annotation["image_id"] = new_image_ids[source["image_id"]]
        annotations.append(annotation)
        class_counts[annotation["category_id"]] += 1

    category_ids = {category["id"] for category in coco["categories"]}
    missing_categories = sorted(category_ids - class_counts.keys())
    if missing_categories:
        raise ValueError(
            f"smoke sequence does not cover categories: {missing_categories}"
        )
    smoke = {
        "info": {
            "description": "AIC2026 Co-DINO 20-update smoke sequence",
            "version": "1.0",
        },
        "licenses": list(coco.get("licenses", [])),
        "images": images,
        "annotations": annotations,
        "categories": list(coco["categories"]),
    }
    report = {
        "images": len(images),
        "unique_files": len({image["file_name"] for image in images}),
        "annotations": len(annotations),
        "optimizer_updates_at_accumulation_16": sample_count // 16,
        "class_counts": {
            str(category_id): class_counts[category_id]
            for category_id in sorted(category_ids)
        },
    }
    return smoke, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/aic2026_coco/annotations"
    )
    parser.add_argument(
        "--manifest",
        action="append",
        help="optional NAME=PATH override; without overrides all canonical manifests are built",
    )
    args = parser.parse_args()
    labels = args.labels.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifests = DEFAULT_MANIFESTS.copy()
    if args.manifest:
        manifests = {}
        for value in args.manifest:
            if "=" not in value:
                raise ValueError(f"expected NAME=PATH: {value}")
            name, raw_path = value.split("=", 1)
            if not name or name in manifests:
                raise ValueError(f"invalid or duplicate manifest name: {name}")
            manifests[name] = Path(raw_path).expanduser().resolve()

    reports = {}
    coco_by_name = {}
    for name, manifest in manifests.items():
        manifest = manifest.expanduser().resolve()
        coco, report = convert_manifest(manifest, labels)
        annotation_path = output / f"{name}.json"
        write_json(annotation_path, coco)
        report["annotation_file"] = str(annotation_path)
        report["annotation_sha256"] = sha256(annotation_path)
        reports[name] = report
        coco_by_name[name] = coco
        print(
            f"{name}: entries={report['entries']} unique={report['unique_paths']} "
            f"boxes={report['annotations']} clipped={report['clipped_boxes']}"
        )

    if "train_balanced" in coco_by_name:
        smoke, smoke_report = make_smoke_subset(coco_by_name["train_balanced"])
        smoke_path = output / "smoke_train.json"
        write_json(smoke_path, smoke)
        smoke_report["annotation_file"] = str(smoke_path)
        smoke_report["annotation_sha256"] = sha256(smoke_path)
        reports["smoke_train"] = smoke_report
        print(
            "smoke_train: "
            f"image={smoke_report['source_image_id']} "
            f"boxes={smoke_report['annotations']}"
        )
        smoke_sequence, sequence_report = make_smoke_sequence(
            coco_by_name["train_balanced"]
        )
        sequence_path = output / "smoke_train_320.json"
        write_json(sequence_path, smoke_sequence)
        sequence_report["annotation_file"] = str(sequence_path)
        sequence_report["annotation_sha256"] = sha256(sequence_path)
        reports["smoke_train_320"] = sequence_report
        print(
            "smoke_train_320: "
            f"images={sequence_report['images']} "
            f"boxes={sequence_report['annotations']} "
            "optimizer_updates=20"
        )

    if {"train", "val", "all"}.issubset(coco_by_name):
        train_paths = {row["file_name"] for row in coco_by_name["train"]["images"]}
        val_paths = {row["file_name"] for row in coco_by_name["val"]["images"]}
        all_paths = {row["file_name"] for row in coco_by_name["all"]["images"]}
        if train_paths & val_paths:
            raise ValueError("grouped COCO train/validation image overlap")
        if train_paths | val_paths != all_paths:
            raise ValueError("all-data manifest is not the grouped train/validation union")
        reports["split_audit"] = {
            "train_val_overlap": 0,
            "union_equals_all": True,
            "train_unique": len(train_paths),
            "val_unique": len(val_paths),
            "all_unique": len(all_paths),
        }
    report_path = output.parent / "conversion_report.json"
    write_json(report_path, reports)
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
