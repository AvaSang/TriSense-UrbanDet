#!/usr/bin/env python3
"""Evaluate YOLO txt predictions exactly as specified by the AIC2026 PDF.

Ground truth rows are ``class cx cy w h``. Prediction rows append confidence.
For every class and IoU threshold, predictions are sorted globally by score and
greedily matched to the highest-IoU *unmatched* GT in the same image. AP is the
arithmetic mean of the 101 interpolated precision values, not trapezoidal area.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


IOU_THRESHOLDS = np.arange(0.50, 0.951, 0.05)


def xywh_to_xyxy(box: list[float]) -> np.ndarray:
    cx, cy, width, height = box
    return np.array(
        [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2],
        dtype=np.float64,
    )


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.empty(0, dtype=np.float64)
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.maximum(bottom_right - top_left, 0), axis=1)
    area_a = np.prod(np.maximum(box[2:] - box[:2], 0))
    area_b = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    union = area_a + area_b - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def read_rows(path: Path, expected_fields: int) -> list[list[float]]:
    if not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != expected_fields:
            raise ValueError(f"{path}:{line_number}: expected {expected_fields} fields")
        rows.append([float(value) for value in fields])
    return rows


def interpolated_ap(tp: np.ndarray, fp: np.ndarray, num_gt: int) -> float:
    if num_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    tp_cumulative = np.cumsum(tp)
    fp_cumulative = np.cumsum(fp)
    recall = tp_cumulative / num_gt
    precision = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1)
    samples = np.linspace(0.0, 1.0, 101)
    values = [precision[recall >= point].max(initial=0.0) for point in samples]
    return float(np.mean(values))


def evaluate(
    prediction_dir: Path,
    ground_truth_dir: Path,
    image_stems: list[str],
    num_classes: int,
    require_all: bool,
    min_confidence: float = 0.0,
) -> dict:
    ground_truth: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    predictions: dict[int, list[tuple[float, str, np.ndarray]]] = defaultdict(list)

    for stem in image_stems:
        gt_path = ground_truth_dir / f"{stem}.txt"
        pred_path = prediction_dir / f"{stem}.txt"
        if require_all and not pred_path.exists():
            raise FileNotFoundError(f"missing prediction: {pred_path}")

        grouped_gt: dict[int, list[np.ndarray]] = defaultdict(list)
        for row in read_rows(gt_path, 5):
            class_id = int(row[0])
            if not 0 <= class_id < num_classes or row[0] != class_id:
                raise ValueError(f"illegal GT class in {gt_path}: {row[0]}")
            grouped_gt[class_id].append(xywh_to_xyxy(row[1:5]))
        for class_id, boxes in grouped_gt.items():
            ground_truth[class_id][stem] = np.stack(boxes)

        rows = read_rows(pred_path, 6)
        if len(rows) > 100:
            rows = sorted(rows, key=lambda row: row[5], reverse=True)[:100]
        for row in rows:
            class_id = int(row[0])
            coords = row[1:5]
            confidence = row[5]
            if (
                not 0 <= class_id < num_classes
                or row[0] != class_id
                or not all(0.0 <= value <= 1.0 for value in coords)
                or not 0.0 <= confidence <= 1.0
            ):
                continue  # PDF: invalid predictions do not participate.
            if confidence < min_confidence:
                continue
            predictions[class_id].append((confidence, stem, xywh_to_xyxy(coords)))

    per_threshold = np.full((num_classes, len(IOU_THRESHOLDS)), np.nan)
    gt_counts = np.zeros(num_classes, dtype=int)
    for class_id in range(num_classes):
        gt_counts[class_id] = sum(len(boxes) for boxes in ground_truth[class_id].values())
        ordered = sorted(predictions[class_id], key=lambda item: item[0], reverse=True)
        for threshold_index, threshold in enumerate(IOU_THRESHOLDS):
            matched = {
                stem: np.zeros(len(boxes), dtype=bool)
                for stem, boxes in ground_truth[class_id].items()
            }
            tp = np.zeros(len(ordered), dtype=np.float64)
            fp = np.zeros(len(ordered), dtype=np.float64)
            for prediction_index, (_, stem, box) in enumerate(ordered):
                boxes = ground_truth[class_id].get(stem, np.empty((0, 4)))
                available = ~matched.get(stem, np.empty(0, dtype=bool))
                if available.any():
                    candidate_indices = np.flatnonzero(available)
                    ious = box_iou(box, boxes[candidate_indices])
                    best_local = int(np.argmax(ious))
                    if ious[best_local] >= threshold:
                        matched[stem][candidate_indices[best_local]] = True
                        tp[prediction_index] = 1.0
                        continue
                fp[prediction_index] = 1.0
            per_threshold[class_id, threshold_index] = interpolated_ap(
                tp, fp, int(gt_counts[class_id])
            )

    return {
        "iou_thresholds": IOU_THRESHOLDS.round(2).tolist(),
        "gt_counts": gt_counts.tolist(),
        "per_class_ap50_95": np.nanmean(per_threshold, axis=1).tolist(),
        "per_iou_map": np.nanmean(per_threshold, axis=0).tolist(),
        "map50": float(np.nanmean(per_threshold[:, 0])),
        "map50_95": float(np.nanmean(per_threshold)),
        "min_confidence": min_confidence,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="txt list of image paths/stems")
    parser.add_argument("--num-classes", type=int, default=12)
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    stems = [Path(line).stem for line in args.images.read_text().splitlines() if line.strip()]
    if not 0 <= args.min_confidence <= 1:
        raise ValueError("min-confidence must be in [0, 1]")
    result = evaluate(
        args.pred,
        args.gt,
        stems,
        args.num_classes,
        not args.allow_missing,
        args.min_confidence,
    )
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
