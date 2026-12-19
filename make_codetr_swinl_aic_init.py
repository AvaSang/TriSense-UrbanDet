#!/usr/bin/env python3
"""Map all COCO classification/regression heads in Co-DINO Swin-L to AIC12."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "weight/codetr/co_dino_5scale_swin_large_16e_o365tococo.pth"
DEFAULT_OUTPUT = ROOT / "weight/codetr/co_dino_5scale_swin_large_16e_o365tococo_aic12.pth"
COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)
AIC_NAMES = (
    "person", "boat", "animal", "seat", "sign", "bicycle",
    "car", "ball", "light", "garbage_can", "uav", "tricycle",
)
AIC_TO_COCO_NAMES = {
    "person": ("person",),
    "boat": ("boat",),
    "animal": ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"),
    "seat": ("bench", "chair", "couch"),
    "sign": ("stop sign",),
    "bicycle": ("bicycle",),
    "car": ("car", "motorcycle", "bus", "train", "truck"),
    "ball": ("sports ball",),
    "light": ("traffic light",),
    "garbage_can": COCO_NAMES,
    "uav": ("airplane",),
    "tricycle": ("bicycle", "motorcycle"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_indices() -> list[list[int]]:
    lookup = {name: index for index, name in enumerate(COCO_NAMES)}
    return [[lookup[name] for name in AIC_TO_COCO_NAMES[target]] for target in AIC_NAMES]


def map_class_rows(tensor: torch.Tensor, include_background: bool = False) -> torch.Tensor:
    expected = len(COCO_NAMES) + int(include_background)
    if tensor.shape[0] != expected:
        raise ValueError(f"expected {expected} class rows, got {tuple(tensor.shape)}")
    rows = [tensor[indices].mean(dim=0) for indices in class_indices()]
    if include_background:
        rows.append(tensor[-1])
    return torch.stack(rows)


def map_class_specific_box_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.shape[0] != len(COCO_NAMES) * 4:
        raise ValueError(f"expected 320 box-regression rows, got {tuple(tensor.shape)}")
    grouped = tensor.reshape(len(COCO_NAMES), 4, *tensor.shape[1:])
    rows = [grouped[indices].mean(dim=0) for indices in class_indices()]
    return torch.stack(rows).reshape(len(AIC_NAMES) * 4, *tensor.shape[1:])


def adapt_state_dict(state: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], list[str]]:
    mapped = dict(state)
    changed = []
    query_keys = ["query_head.label_embedding.weight"] + [
        f"query_head.cls_branches.{branch}.{suffix}"
        for branch in range(7)
        for suffix in ("weight", "bias")
    ]
    sigmoid_keys = ["bbox_head.0.atss_cls.weight", "bbox_head.0.atss_cls.bias"]
    softmax_keys = [
        "roi_head.0.bbox_head.fc_cls.weight",
        "roi_head.0.bbox_head.fc_cls.bias",
    ]
    regression_keys = [
        "roi_head.0.bbox_head.fc_reg.weight",
        "roi_head.0.bbox_head.fc_reg.bias",
    ]
    expected_keys = query_keys + sigmoid_keys + softmax_keys + regression_keys
    missing = [key for key in expected_keys if key not in state]
    if missing:
        raise KeyError(f"missing Co-DINO head tensors: {missing}")
    for key in query_keys + sigmoid_keys:
        mapped[key] = map_class_rows(state[key])
        changed.append(key)
    for key in softmax_keys:
        mapped[key] = map_class_rows(state[key], include_background=True)
        changed.append(key)
    for key in regression_keys:
        mapped[key] = map_class_specific_box_rows(state[key])
        changed.append(key)
    return mapped, changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    checkpoint = torch.load(source, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    mapped, changed = adapt_state_dict(state)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    torch.save(
        {
            "state_dict": mapped,
            "meta": {
                "source": str(source),
                "source_sha256": sha256(source),
                "adapter": Path(__file__).name,
                "aic_classes": AIC_NAMES,
                "aic_to_coco_names": AIC_TO_COCO_NAMES,
                "mapped_tensors": changed,
                "optimizer_intentionally_removed": True,
            },
        },
        temporary,
    )
    temporary.replace(output)
    report = {
        "source": str(source),
        "source_sha256": sha256(source),
        "output": str(output),
        "output_sha256": sha256(output),
        "state_tensors": len(mapped),
        "mapped_tensors": len(changed),
        "mapped_tensor_names": changed,
        "mapping": AIC_TO_COCO_NAMES,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
