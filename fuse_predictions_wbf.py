#!/usr/bin/env python3
"""Fuse multi-view or multi-model prediction boxes with weighted averaging."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np


def read(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes, scores, classes = [], [], []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 6:
            continue
        class_id, x, y, w, h, score = map(float, fields)
        boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        scores.append(score)
        classes.append(int(class_id))
    return (
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        np.asarray(scores, dtype=np.float32),
        np.asarray(classes, dtype=np.int64),
    )


def fuse(
    boxes,
    scores,
    classes,
    threshold: float,
    source_count: int,
    score_mode: str,
    box_power: float,
    score_blend: float,
    source_ids: np.ndarray | None = None,
    source_weights: np.ndarray | None = None,
    max_output: int = 100,
):
    if max_output <= 0:
        raise ValueError("max_output must be positive")
    if source_ids is not None:
        source_ids = np.asarray(source_ids, dtype=np.int64)
        if len(source_ids) != len(boxes):
            raise ValueError("source_ids must align with boxes")
        if source_weights is None:
            source_weights = np.ones(source_count, dtype=np.float64)
        else:
            source_weights = np.asarray(source_weights, dtype=np.float64)
        if len(source_weights) != source_count or np.any(source_weights <= 0):
            raise ValueError("source_weights must contain one positive value per source")
    output = []
    for class_id in np.unique(classes):
        indices = np.flatnonzero(classes == class_id)
        indices = indices[np.argsort(-scores[indices])]
        while len(indices):
            seed = int(indices[0])
            candidates = indices
            xx1 = np.maximum(boxes[seed, 0], boxes[candidates, 0])
            yy1 = np.maximum(boxes[seed, 1], boxes[candidates, 1])
            xx2 = np.minimum(boxes[seed, 2], boxes[candidates, 2])
            yy2 = np.minimum(boxes[seed, 3], boxes[candidates, 3])
            intersection = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            seed_area = (boxes[seed, 2] - boxes[seed, 0]) * (boxes[seed, 3] - boxes[seed, 1])
            areas = (boxes[candidates, 2] - boxes[candidates, 0]) * (
                boxes[candidates, 3] - boxes[candidates, 1]
            )
            overlaps = intersection / np.maximum(seed_area + areas - intersection, 1e-9)
            overlaps[0] = 1.0  # retain even a degenerate seed box and guarantee progress
            members = candidates[overlaps > threshold]
            if source_ids is not None:
                # A source may retain two highly overlapping boxes after NMS.
                # Keep only its highest-confidence member so it cannot vote
                # multiple times in either box coordinates or consensus score.
                members = np.asarray(
                    [
                        max(
                            members[source_ids[members] == source_id],
                            key=lambda index: float(scores[index]),
                        )
                        for source_id in np.unique(source_ids[members])
                    ],
                    dtype=np.int64,
                )
                model_weights = source_weights[source_ids[members]]
            else:
                model_weights = np.ones(len(members), dtype=np.float64)
            weights = np.maximum(
                np.power(scores[members].astype(np.float64), box_power) * model_weights,
                1e-9,
            )
            if not np.isfinite(weights).all() or weights.sum() <= 0:
                weights = np.ones(len(members), dtype=np.float64)
            box = np.average(boxes[members], axis=0, weights=weights)
            maximum = float(scores[members].max())
            if source_ids is None:
                consensus = float(scores[members].sum() / source_count)
            else:
                consensus = float(
                    np.sum(scores[members] * model_weights) / np.sum(source_weights)
                )
            if score_mode == "max":
                score = maximum
            elif score_mode == "mean-all":
                score = consensus
            else:
                score = (maximum + 1e-12) ** (1 - score_blend) * (
                    consensus + 1e-12
                ) ** score_blend
            output.append((score, int(class_id), box))
            indices = candidates[overlaps <= threshold]
    return sorted(output, reverse=True, key=lambda row: row[0])[:max_output]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ious", default="0.5,0.6,0.7,0.8")
    parser.add_argument("--score-mode", choices=("max", "mean-all", "blend"), default="max")
    parser.add_argument("--score-blend", type=float, default=0.5)
    parser.add_argument("--box-power", type=float, default=2.0)
    parser.add_argument(
        "--max-output",
        type=int,
        default=100,
        help="clusters retained per image; values above 100 are intermediate artifacts only",
    )
    parser.add_argument(
        "--source-weights",
        help="optional comma-separated positive weights aligned with --sources",
    )
    parser.add_argument(
        "--classes",
        help="optional comma-separated class ids; useful before class-wise routing",
    )
    args = parser.parse_args()
    source_name_sets = [{path.name for path in source.glob("*.txt")} for source in args.sources]
    if not source_name_sets[0]:
        raise FileNotFoundError(f"no prediction TXT files under {args.sources[0]}")
    if any(names != source_name_sets[0] for names in source_name_sets[1:]):
        raise ValueError("all prediction sources must contain the same TXT filenames")
    names = sorted(source_name_sets[0])
    source_weights = (
        np.asarray([float(value) for value in args.source_weights.split(",")], dtype=np.float64)
        if args.source_weights
        else np.ones(len(args.sources), dtype=np.float64)
    )
    if len(source_weights) != len(args.sources) or np.any(source_weights <= 0):
        raise ValueError("--source-weights must have one positive value per source")
    thresholds = [float(value) for value in args.ious.split(",")]
    outputs = {
        threshold: args.output.parent / f"{args.output.name}_iou{threshold:.2f}".replace(".", "p")
        for threshold in thresholds
    }
    for directory in outputs.values():
        directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        parts = [read(source / name) for source in args.sources]
        boxes = np.concatenate([part[0] for part in parts])
        scores = np.concatenate([part[1] for part in parts])
        classes = np.concatenate([part[2] for part in parts])
        source_ids = np.concatenate(
            [np.full(len(part[0]), index, dtype=np.int64) for index, part in enumerate(parts)]
        )
        if args.classes:
            allowed = np.asarray([int(value) for value in args.classes.split(",")], dtype=np.int64)
            keep = np.isin(classes, allowed)
            boxes, scores, classes, source_ids = (
                boxes[keep], scores[keep], classes[keep], source_ids[keep]
            )
        for threshold, directory in outputs.items():
            rows = []
            for score, class_id, (x1, y1, x2, y2) in fuse(
                boxes,
                scores,
                classes,
                threshold,
                len(args.sources),
                args.score_mode,
                args.box_power,
                args.score_blend,
                source_ids,
                source_weights,
                args.max_output,
            ):
                rows.append(
                    f"{class_id} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} "
                    f"{x2-x1:.8f} {y2-y1:.8f} {score:.8f}"
                )
            (directory / name).write_text("\n".join(rows) + ("\n" if rows else ""))
    for threshold, directory in outputs.items():
        archive = directory.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
            for path in sorted(directory.glob("*.txt")):
                handle.write(path, arcname=path.name)
        metadata = {
            "sources": [str(path.resolve()) for path in args.sources],
            "source_weights": source_weights.tolist(),
            "iou": threshold,
            "score_mode": args.score_mode,
            "score_blend": args.score_blend,
            "box_power": args.box_power,
            "max_output": args.max_output,
            "classes": args.classes,
            "images": len(names),
        }
        directory.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"wrote {archive}")


if __name__ == "__main__":
    main()
