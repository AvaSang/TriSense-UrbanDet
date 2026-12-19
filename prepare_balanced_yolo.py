#!/usr/bin/env python3
"""Create a deterministic class-aware training list for macro-mAP fine-tuning."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


CLASS_NAMES = (
    "person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball",
    "light", "garbage_can", "uav", "tricycle",
)
ROOT = Path(__file__).resolve().parent
LABEL_ROOT = ROOT / "data/labels_original"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data/aic2026_rgb",
        help="dataset view containing train.txt, val.txt, and dataset.yaml",
    )
    parser.add_argument(
        "--label-root",
        type=Path,
        default=LABEL_ROOT,
        help="directory containing YOLO label TXT files",
    )
    parser.add_argument("--target-images", type=int, default=400)
    parser.add_argument("--max-repeat", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--suffix", default="", help="optional output-name suffix")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    label_root = args.label_root.expanduser().resolve()
    train_paths = [Path(x) for x in (data_root / "train.txt").read_text().splitlines() if x]
    image_classes: dict[Path, set[int]] = {}
    image_counts: Counter[int] = Counter()
    for image in train_paths:
        label = label_root / f"{image.stem}.txt"
        classes = {int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()}
        image_classes[image] = classes
        image_counts.update(classes)

    repeat_factors: dict[Path, int] = {}
    balanced: list[Path] = []
    for image in train_paths:
        factors = [
            min(args.max_repeat, max(1, round(args.target_images / image_counts[class_id])))
            for class_id in image_classes[image]
        ]
        repeat = max(factors, default=1)
        repeat_factors[image] = repeat
        balanced.extend([image] * repeat)
    random.Random(args.seed).shuffle(balanced)

    suffix = f"_{args.suffix}" if args.suffix else ""
    train_output = data_root / f"train_balanced{suffix}.txt"
    train_output.write_text("".join(f"{path}\n" for path in balanced))
    yaml_output = data_root / f"dataset_balanced{suffix}.yaml"
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
    yaml_output.write_text(
        f"path: {data_root}\n"
        f"train: {train_output.name}\n"
        "val: val.txt\n"
        "nc: 12\n"
        f"names:\n{names}\n"
    )

    effective_counts: Counter[int] = Counter()
    for image, repeat in repeat_factors.items():
        for class_id in image_classes[image]:
            effective_counts[class_id] += repeat
    report = {
        "data_root": str(data_root),
        "label_root": str(label_root),
        "source_images": len(train_paths),
        "balanced_entries": len(balanced),
        "target_images": args.target_images,
        "max_repeat": args.max_repeat,
        "seed": args.seed,
        "original_class_image_counts": {
            CLASS_NAMES[i]: image_counts[i] for i in range(len(CLASS_NAMES))
        },
        "effective_class_image_counts": {
            CLASS_NAMES[i]: effective_counts[i] for i in range(len(CLASS_NAMES))
        },
        "repeat_histogram": dict(sorted(Counter(repeat_factors.values()).items())),
    }
    (data_root / f"balanced_report{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(yaml_output)


if __name__ == "__main__":
    main()
