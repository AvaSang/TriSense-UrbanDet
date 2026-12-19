#!/usr/bin/env python3
"""Build reproducible high-confidence submissions for sparsely labelled tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sanitize_submission import write_deterministic_flat_zip


@dataclass(frozen=True)
class Row:
    class_id: int
    score: float
    text: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_texts(source: Path) -> dict[str, str]:
    if source.is_dir():
        return {path.name: path.read_text() for path in sorted(source.glob("*.txt"))}
    if source.suffix.lower() != ".zip":
        raise ValueError(f"submission source must be a directory or ZIP: {source}")
    with zipfile.ZipFile(source) as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(".txt"))
        if any(Path(name).name != name for name in names):
            raise ValueError(f"submission ZIP must be flat: {source}")
        return {name: archive.read(name).decode("utf-8") for name in names}


def parse(texts: dict[str, str]) -> dict[str, list[Row]]:
    parsed: dict[str, list[Row]] = {}
    for name, text in texts.items():
        rows = []
        for number, line in enumerate(text.splitlines(), 1):
            fields = line.split()
            if len(fields) != 6:
                raise ValueError(f"{name}:{number}: expected six fields")
            values = [float(field) for field in fields]
            class_id = int(values[0])
            if (
                values[0] != class_id
                or not 0 <= class_id < 12
                or not all(math.isfinite(value) for value in values)
                or not 0 <= values[5] <= 1
            ):
                raise ValueError(f"{name}:{number}: invalid row")
            rows.append(Row(class_id, values[5], line))
        parsed[name] = rows
    return parsed


def manifest_sha256(texts: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(texts):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(texts[name].encode())
        digest.update(b"\0")
    return digest.hexdigest()


def threshold_name(threshold: float) -> str:
    return f"abs_conf{threshold:.2f}".replace(".", "p")


def density_name(prefix: str, threshold: float, scale: float) -> str:
    name = f"{prefix}_ref_conf{threshold:.2f}".replace(".", "p")
    if not math.isclose(scale, 1.0):
        name += f"_scale{scale:.2f}".replace(".", "p")
    return name


def flatten(rows: dict[str, list[Row]]) -> list[tuple[str, int, Row]]:
    return [
        (name, index, row)
        for name in sorted(rows)
        for index, row in enumerate(rows[name])
    ]


def keep_top_by_budget(
    rows: dict[str, list[Row]], budgets: dict[int, int] | int
) -> dict[str, list[Row]]:
    flat = flatten(rows)
    if isinstance(budgets, int):
        selected = sorted(flat, key=lambda item: (-item[2].score, item[0], item[1]))[:budgets]
    else:
        selected = []
        for class_id, budget in sorted(budgets.items()):
            class_rows = [item for item in flat if item[2].class_id == class_id]
            selected.extend(
                sorted(class_rows, key=lambda item: (-item[2].score, item[0], item[1]))[:budget]
            )
    selected_keys = {(name, index) for name, index, _ in selected}
    return {
        name: [row for index, row in enumerate(image_rows) if (name, index) in selected_keys]
        for name, image_rows in rows.items()
    }


def write_variant(
    output: Path, rows: dict[str, list[Row]], expected_names: set[str]
) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    for stale in output.glob("*.txt"):
        stale.unlink()
    paths = []
    counts: Counter[int] = Counter()
    scores = []
    scores_by_class: dict[int, list[float]] = {class_id: [] for class_id in range(12)}
    for name in sorted(expected_names):
        image_rows = sorted(rows.get(name, []), key=lambda row: row.score, reverse=True)[:100]
        path = output / name
        path.write_text("\n".join(row.text for row in image_rows) + ("\n" if image_rows else ""))
        paths.append(path)
        counts.update(row.class_id for row in image_rows)
        scores.extend(row.score for row in image_rows)
        for row in image_rows:
            scores_by_class[row.class_id].append(row.score)
    archive = output.with_suffix(".zip")
    write_deterministic_flat_zip(paths, archive)
    return {
        "directory": str(output.resolve()),
        "archive": str(archive.resolve()),
        "archive_sha256": sha256(archive),
        "files": len(paths),
        "rows": len(scores),
        "mean_rows_per_image": len(scores) / len(paths),
        "min_score": min(scores) if scores else None,
        "min_score_by_class": [
            min(scores_by_class[class_id]) if scores_by_class[class_id] else None
            for class_id in range(12)
        ],
        "class_counts": [counts[class_id] for class_id in range(12)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-threshold", type=float, default=0.6)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.6, 0.7])
    parser.add_argument(
        "--density-scales",
        type=float,
        nargs="+",
        default=[1.0],
        help="multipliers for reference-derived global and per-class row budgets",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-files", type=int, default=1000)
    args = parser.parse_args()
    if not 0 <= args.reference_threshold <= 1 or any(
        not 0 <= threshold <= 1 for threshold in args.thresholds
    ):
        raise ValueError("all confidence thresholds must be in [0, 1]")
    if any(scale <= 0 for scale in args.density_scales):
        raise ValueError("density scales must be positive")

    candidate_texts = load_texts(args.input)
    reference_texts = load_texts(args.reference)
    if len(candidate_texts) != args.expected_files or len(reference_texts) != args.expected_files:
        raise ValueError(
            f"expected {args.expected_files} files; got candidate={len(candidate_texts)}, "
            f"reference={len(reference_texts)}"
        )
    if set(candidate_texts) != set(reference_texts):
        raise ValueError("candidate and reference filenames differ")

    candidate = parse(candidate_texts)
    reference = parse(reference_texts)
    reference_kept = {
        name: [row for row in rows if row.score >= args.reference_threshold]
        for name, rows in reference.items()
    }
    reference_counts = Counter(
        row.class_id for rows in reference_kept.values() for row in rows
    )
    reference_total = sum(reference_counts.values())

    args.output_root.mkdir(parents=True, exist_ok=True)
    variants: dict[str, dict[str, object]] = {}
    for threshold in args.thresholds:
        name = threshold_name(threshold)
        kept = {
            filename: [row for row in rows if row.score >= threshold]
            for filename, rows in candidate.items()
        }
        variants[name] = write_variant(args.output_root / name, kept, set(candidate))

    for scale in args.density_scales:
        global_name = density_name("density_global", args.reference_threshold, scale)
        global_budget = round(reference_total * scale)
        variants[global_name] = write_variant(
            args.output_root / global_name,
            keep_top_by_budget(candidate, global_budget),
            set(candidate),
        )
        variants[global_name]["target_density_scale"] = scale
        class_name = density_name("density_perclass", args.reference_threshold, scale)
        class_budgets = {
            class_id: round(reference_counts[class_id] * scale)
            for class_id in range(12)
        }
        variants[class_name] = write_variant(
            args.output_root / class_name,
            keep_top_by_budget(candidate, class_budgets),
            set(candidate),
        )
        variants[class_name]["target_density_scale"] = scale

    metadata = {
        "protocol": "hidden-test sparse-label calibration anchored to a prior leaderboard result",
        "input": str(args.input.resolve()),
        "input_manifest_sha256": manifest_sha256(candidate_texts),
        "reference": str(args.reference.resolve()),
        "reference_manifest_sha256": manifest_sha256(reference_texts),
        "reference_threshold": args.reference_threshold,
        "reference_rows": reference_total,
        "reference_class_counts": [reference_counts[class_id] for class_id in range(12)],
        "variants": variants,
    }
    metadata_path = args.output_root / "sparse_calibration.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
