#!/usr/bin/env python3
"""Run Co-DETR inference and emit flat AIC YOLO prediction TXT files."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import cv2
import mmcv
import numpy as np


ROOT = Path(__file__).resolve().parent
CODETR = ROOT / "third_party" / "Co-DETR"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_inference_scale(raw: str) -> tuple[int, int]:
    try:
        width, height = (int(value) for value in raw.lower().split("x", 1))
    except ValueError as error:
        raise ValueError(f"invalid inference scale {raw!r}; expected WIDTHxHEIGHT") from error
    if width <= 0 or height <= 0:
        raise ValueError("inference scale dimensions must be positive")
    return width, height


def config_with_inference_scale(
    config: Path, inference_scale: tuple[int, int]
) -> mmcv.Config:
    """Return a fresh config with exactly one test-time resize overridden."""
    runtime = mmcv.Config.fromfile(str(config))
    matches = [
        transform
        for transform in runtime.data.test.pipeline
        if transform.get("type") == "MultiScaleFlipAug"
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one MultiScaleFlipAug in {config}, found {len(matches)}"
        )
    matches[0]["img_scale"] = tuple(inference_scale)
    return runtime


def load_codetr_api():
    # See codetr_compat/sitecustomize.py. Inference can apply the same narrow
    # shim before importing the vendored mmdet package.
    if mmcv.__version__ == "1.7.2":
        mmcv.__version__ = "1.7.0"
    sys.path.insert(0, str(CODETR))
    import projects  # noqa: F401
    from mmdet.apis import inference_detector, init_detector

    return init_detector, inference_detector


def resolve_images(source: Path | None, manifest: Path | None) -> list[Path]:
    if (source is None) == (manifest is None):
        raise ValueError("provide exactly one of source or manifest")
    if manifest is not None:
        paths = [
            Path(line).expanduser().resolve()
            for line in manifest.read_text().splitlines()
            if line.strip()
        ]
    else:
        paths = sorted(
            path.resolve()
            for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    if not paths:
        raise FileNotFoundError("no input images")
    stems = [path.stem for path in paths]
    if len(stems) != len(set(stems)):
        raise ValueError("input image stems must be unique")
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    return paths


def result_rows(
    result: list[np.ndarray],
    image_width: int,
    image_height: int,
    threshold: float,
    max_det: int,
) -> list[str]:
    candidates = []
    if len(result) != 12:
        raise ValueError(f"expected 12 result classes, got {len(result)}")
    for class_id, detections in enumerate(result):
        for x1, y1, x2, y2, score in np.asarray(detections).reshape(-1, 5):
            if not np.isfinite((x1, y1, x2, y2, score)).all() or score < threshold:
                continue
            x1 = float(np.clip(x1, 0, image_width))
            y1 = float(np.clip(y1, 0, image_height))
            x2 = float(np.clip(x2, 0, image_width))
            y2 = float(np.clip(y2, 0, image_height))
            if x2 <= x1 or y2 <= y1:
                continue
            candidates.append((float(score), class_id, x1, y1, x2, y2))
    candidates.sort(reverse=True, key=lambda row: row[0])
    rows = []
    for score, class_id, x1, y1, x2, y2 in candidates[:max_det]:
        rows.append(
            f"{class_id} {(x1+x2)/(2*image_width):.8f} "
            f"{(y1+y2)/(2*image_height):.8f} {(x2-x1)/image_width:.8f} "
            f"{(y2-y1)/image_height:.8f} {score:.8f}"
        )
    return rows


def infer(
    config: Path,
    weights: Path,
    images: list[Path],
    output: Path,
    device: str,
    threshold: float,
    max_det: int,
    inference_scale: tuple[int, int] | None = None,
) -> dict:
    init_detector, inference_detector = load_codetr_api()
    runtime_config = (
        str(config)
        if inference_scale is None
        else config_with_inference_scale(config, inference_scale)
    )
    model = init_detector(runtime_config, str(weights), device=device)
    output.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    for index, image_path in enumerate(images, 1):
        image_header = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_header is None:
            raise ValueError(f"failed to read {image_path}")
        # Pass the filename so the configured loader remains authoritative.
        # RGB configs use LoadImageFromFile; multimodal configs use the local
        # five-page TIFF loader. Feeding a NumPy array would silently replace
        # either one with LoadImageFromWebcam.
        result = inference_detector(model, str(image_path))
        if isinstance(result, tuple):
            result = result[0]
        rows = result_rows(
            result,
            image_header.shape[1],
            image_header.shape[0],
            threshold,
            max_det,
        )
        (output / f"{image_path.stem}.txt").write_text(
            "\n".join(rows) + ("\n" if rows else "")
        )
        total_rows += len(rows)
        if index % 50 == 0 or index == len(images):
            print(f"Co-DETR inference {index}/{len(images)}", flush=True)
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(output.glob("*.txt")):
            handle.write(path, arcname=path.name)
    metadata = {
        "config": str(config),
        "config_sha256": sha256(config),
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "device": device,
        "threshold": threshold,
        "max_det": max_det,
        "inference_scale": list(inference_scale) if inference_scale is not None else None,
        "images": len(images),
        "rows": total_rows,
        "output": str(output),
        "archive": str(archive),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--images", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument("--scale", type=parse_inference_scale)
    args = parser.parse_args()
    if args.max_det <= 0 or not 0 <= args.threshold <= 1:
        raise ValueError("invalid threshold or max-det")
    metadata = infer(
        args.config.expanduser().resolve(),
        args.weights.expanduser().resolve(),
        resolve_images(args.source, args.images),
        args.output.expanduser().resolve(),
        args.device,
        args.threshold,
        args.max_det,
        args.scale,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
