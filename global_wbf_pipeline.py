#!/usr/bin/env python3
"""Select a conservative global WBF recipe and replay it on Phase-2 data.

Only global choices are searched: model subset, IoU, score aggregation, and
box-weight exponent.  There is no class-wise or image-wise routing.  If the
best fusion does not beat the strongest single source by ``--min-gain``, the
recorded recipe falls back to that single source.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from evaluate_official import evaluate
from fuse_predictions_wbf import fuse, read


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"expected NAME=PATH, got: {value}")
    name, raw_path = value.split("=", 1)
    if not name or not raw_path or any(character.isspace() for character in name):
        raise ValueError(f"invalid named path: {value}")
    return name, Path(raw_path).expanduser().resolve()


def prediction_fingerprint(directory: Path, names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def resolve_validation_source(name: str, selection_path: Path) -> dict:
    if not selection_path.is_file():
        raise FileNotFoundError(selection_path)
    selection = json.loads(selection_path.read_text())
    selected_sha = selection["selected_sha256"]
    matches = [
        candidate
        for candidate in selection["candidates"]
        if candidate["sha256"] == selected_sha
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{selection_path}: expected one candidate for selected SHA, found {len(matches)}"
        )
    candidate = matches[0]
    selected_prediction_dir = selection.get("selected_prediction_dir")
    if selected_prediction_dir is not None:
        prediction_dir = Path(selected_prediction_dir).expanduser().resolve()
        metrics_path = Path(selection["selected_metrics_path"]).expanduser().resolve()
        if not prediction_dir.is_dir() or not metrics_path.is_file():
            raise FileNotFoundError(
                prediction_dir if not prediction_dir.is_dir() else metrics_path
            )
        reported_score = float(selection["selected_official_map50_95"])
    elif "metrics_path" in candidate:
        selected_evaluation = candidate
    else:
        selected_resolution = selection.get("selected_resolution")
        selected_nms_iou = selection.get("selected_nms_iou")
        evaluations = candidate.get("evaluations")
        if not isinstance(evaluations, list):
            raise ValueError(
                f"{selection_path}: selected candidate has neither metrics_path nor evaluations"
            )
        evaluation_matches = [
            evaluation
            for evaluation in evaluations
            if evaluation.get("sha256") == selected_sha
            and evaluation.get("resolution") == selected_resolution
            and evaluation.get("nms_iou") == selected_nms_iou
        ]
        if len(evaluation_matches) != 1:
            raise ValueError(
                f"{selection_path}: expected one selected checkpoint-resolution evaluation, "
                f"found {len(evaluation_matches)}"
            )
        selected_evaluation = evaluation_matches[0]
    if selected_prediction_dir is None:
        metrics_path = Path(selected_evaluation["metrics_path"]).expanduser().resolve()
        report = json.loads(metrics_path.read_text())
        prediction_dir = Path(
            selected_evaluation.get("prediction_dir", metrics_path.parent / "predictions")
        ).expanduser().resolve()
        reported_score = float(
            selected_evaluation.get(
                "official_map50_95", report["official_metrics"]["map50_95"]
            )
        )
    selected_score = float(selection["selected_official_map50_95"])
    if not np.isclose(selected_score, reported_score, atol=1e-12, rtol=0):
        raise ValueError(f"selection/metric score mismatch for {name}")
    selected_inference = selection.get("selected_inference", {})
    return {
        "name": name,
        "selection": str(selection_path),
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "weights_sha256": selected_sha,
        "inference_method": selected_inference.get("method", "single"),
        "inference_resolution": selected_inference.get(
            "resolutions", selection.get("selected_resolution")
        ),
        "nms_iou": selection.get("selected_nms_iou"),
        "prediction_dir": str(prediction_dir),
        "reported_map50_95": selected_score,
    }


def validate_prediction_names(directory: Path, expected_names: list[str]) -> None:
    actual = sorted(path.name for path in directory.glob("*.txt"))
    if actual != expected_names:
        missing = sorted(set(expected_names) - set(actual))[:5]
        extra = sorted(set(actual) - set(expected_names))[:5]
        raise ValueError(
            f"prediction file set mismatch under {directory}; missing={missing}, extra={extra}"
        )


def render_rows(rows: list[tuple[float, int, np.ndarray]]) -> str:
    lines = []
    for score, class_id, (x1, y1, x2, y2) in rows:
        lines.append(
            f"{class_id} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} "
            f"{x2-x1:.8f} {y2-y1:.8f} {score:.8f}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def fuse_directories(
    source_dirs: list[Path],
    names: list[str],
    output: Path,
    iou: float,
    score_mode: str,
    score_blend: float,
    box_power: float,
    max_output: int,
    source_weights: np.ndarray | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in names:
        parts = [read(directory / name) for directory in source_dirs]
        boxes = np.concatenate([part[0] for part in parts])
        scores = np.concatenate([part[1] for part in parts])
        classes = np.concatenate([part[2] for part in parts])
        source_ids = np.concatenate(
            [
                np.full(len(part[0]), index, dtype=np.int64)
                for index, part in enumerate(parts)
            ]
        )
        rows = fuse(
            boxes,
            scores,
            classes,
            iou,
            len(source_dirs),
            score_mode,
            box_power,
            score_blend,
            source_ids,
            (
                np.ones(len(source_dirs), dtype=np.float64)
                if source_weights is None
                else source_weights
            ),
            max_output,
        )
        (output / name).write_text(render_rows(rows))


def replace_directory(source: Path, destination: Path) -> None:
    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(destination)
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def write_archive(directory: Path) -> Path:
    archive = directory.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(directory.glob("*.txt")):
            handle.write(path, arcname=path.name)
    return archive


def score_modes(blends: list[float]) -> list[tuple[str, float]]:
    return [("mean-all", 0.0), *(("blend", blend) for blend in blends)]


def source_weight_profiles(
    source_names: list[str],
    baseline_scores: dict[str, float],
    policies: list[str] | None = None,
) -> list[dict]:
    """Return conservative global weight profiles aligned to ``source_names``."""
    available = ("equal", "global_map_squared")
    policies = list(available) if policies is None else policies
    if not policies or len(policies) != len(set(policies)):
        raise ValueError("source weight policies must be nonempty and unique")
    unknown = set(policies) - set(available)
    if unknown:
        raise ValueError(f"unknown source weight policies: {sorted(unknown)}")
    equal = np.ones(len(source_names), dtype=np.float64)
    quality = np.asarray([baseline_scores[name] ** 2 for name in source_names], dtype=np.float64)
    if not np.isfinite(quality).all() or np.any(quality <= 0):
        raise ValueError("baseline scores must be finite and positive for quality weighting")
    quality /= quality.mean()
    profiles = [
        {"policy": "equal", "weights": equal.tolist()},
        {"policy": "global_map_squared", "weights": quality.tolist()},
    ]
    return [profile for profile in profiles if profile["policy"] in policies]


def search(args: argparse.Namespace) -> None:
    named_selections = [parse_named_path(value) for value in args.source]
    source_names = [name for name, _ in named_selections]
    if len(source_names) != len(set(source_names)):
        raise ValueError("source names must be unique")
    if len(source_names) < 2:
        raise ValueError("global WBF search requires at least two sources")

    image_stems = [
        Path(line).stem for line in args.images.read_text().splitlines() if line.strip()
    ]
    if len(image_stems) != len(set(image_stems)):
        raise ValueError("image manifest contains duplicate stems")
    file_names = sorted(f"{stem}.txt" for stem in image_stems)
    sources = [resolve_validation_source(name, path) for name, path in named_selections]
    for source in sources:
        directory = Path(source["prediction_dir"])
        validate_prediction_names(directory, file_names)
        source["prediction_sha256"] = prediction_fingerprint(directory, file_names)

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    work = output / ".work_predictions"
    work.mkdir(exist_ok=True)
    baseline_rows = []
    for source in sources:
        metrics = evaluate(
            Path(source["prediction_dir"]), args.gt, image_stems, args.num_classes, True
        )
        measured = float(metrics["map50_95"])
        if not np.isclose(measured, source["reported_map50_95"], atol=1e-10, rtol=0):
            raise ValueError(f"official metric replay mismatch for {source['name']}")
        baseline_rows.append(
            {"source": source["name"], "map50_95": measured, "map50": metrics["map50"]}
        )
    baseline_scores = {row["source"]: row["map50_95"] for row in baseline_rows}

    ious = [float(value) for value in args.ious.split(",")]
    powers = [float(value) for value in args.box_powers.split(",")]
    blends = [float(value) for value in args.score_blends.split(",")]
    weight_policies = getattr(
        args, "source_weight_policies", "equal,global_map_squared"
    ).split(",")
    if any(not 0 <= value <= 1 for value in blends):
        raise ValueError("score blends must be in [0, 1]")
    candidates = []
    best_candidate = None
    maximum_sources = args.max_sources or len(sources)
    for count in range(args.min_sources, min(maximum_sources, len(sources)) + 1):
        for subset in itertools.combinations(range(len(sources)), count):
            directories = [Path(sources[index]["prediction_dir"]) for index in subset]
            subset_names = [sources[index]["name"] for index in subset]
            weight_profiles = source_weight_profiles(
                subset_names, baseline_scores, weight_policies
            )
            for iou, (mode, blend), power, weight_profile in itertools.product(
                ious, score_modes(blends), powers, weight_profiles
            ):
                source_weights = np.asarray(weight_profile["weights"], dtype=np.float64)
                fuse_directories(
                    directories,
                    file_names,
                    work,
                    iou,
                    mode,
                    blend,
                    power,
                    args.max_output,
                    source_weights,
                )
                metrics = evaluate(work, args.gt, image_stems, args.num_classes, True)
                candidate = {
                    "sources": subset_names,
                    "source_weight_policy": weight_profile["policy"],
                    "source_weights": weight_profile["weights"],
                    "iou": iou,
                    "score_mode": mode,
                    "score_blend": blend,
                    "box_power": power,
                    "max_output": args.max_output,
                    "map50_95": float(metrics["map50_95"]),
                    "map50": float(metrics["map50"]),
                }
                candidates.append(candidate)
                print(json.dumps(candidate, sort_keys=True), flush=True)
                key = (candidate["map50_95"], -len(subset), candidate["map50"])
                if best_candidate is None or key > best_candidate[0]:
                    best_candidate = (key, candidate.copy())

    assert best_candidate is not None
    strongest = max(baseline_rows, key=lambda row: row["map50_95"])
    fusion = best_candidate[1]
    if fusion["map50_95"] >= strongest["map50_95"] + args.min_gain:
        decision = {"method": "wbf", **fusion}
        selected_dirs = [
            Path(next(source["prediction_dir"] for source in sources if source["name"] == name))
            for name in decision["sources"]
        ]
        fuse_directories(
            selected_dirs,
            file_names,
            work,
            decision["iou"],
            decision["score_mode"],
            decision["score_blend"],
            decision["box_power"],
            decision["max_output"],
            np.asarray(decision["source_weights"], dtype=np.float64),
        )
        chosen_map = decision["map50_95"]
    else:
        decision = {
            "method": "single",
            "sources": [strongest["source"]],
            "map50_95": strongest["map50_95"],
            "map50": strongest["map50"],
            "fallback_reason": (
                f"best fusion gain {fusion['map50_95'] - strongest['map50_95']:.9f} "
                f"was below min_gain {args.min_gain:.9f}"
            ),
        }
        single_dir = Path(
            next(
                source["prediction_dir"]
                for source in sources
                if source["name"] == strongest["source"]
            )
        )
        replace_directory(single_dir, work)
        chosen_map = strongest["map50_95"]

    best_predictions = output / "selected_predictions"
    replace_directory(work, best_predictions)
    shutil.rmtree(work)
    archive = write_archive(best_predictions)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "global-only WBF with strict single-model fallback",
        "images": str(args.images.expanduser().resolve()),
        "gt": str(args.gt.expanduser().resolve()),
        "num_classes": args.num_classes,
        "min_gain": args.min_gain,
        "sources": sources,
        "baselines": baseline_rows,
        "grid": {
            "ious": ious,
            "score_modes": [
                {"mode": mode, "blend": blend} for mode, blend in score_modes(blends)
            ],
            "box_powers": powers,
            "min_sources": args.min_sources,
            "max_sources": maximum_sources,
            "source_weight_policies": weight_policies,
            "candidate_count": len(candidates),
        },
        "best_fusion": fusion,
        "decision": decision,
        "selected_official_map50_95": chosen_map,
        "selected_predictions": str(best_predictions),
        "selected_archive": str(archive),
        "candidates": sorted(candidates, key=lambda row: row["map50_95"], reverse=True),
    }
    plan_path = output / "plan.json"
    plan_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"plan": str(plan_path), "decision": decision}, indent=2))


def replay(args: argparse.Namespace) -> None:
    plan_path = args.plan.expanduser().resolve()
    plan = json.loads(plan_path.read_text())
    decision = plan["decision"]
    parsed_sources = [parse_named_path(value) for value in args.source]
    if len({name for name, _ in parsed_sources}) != len(parsed_sources):
        raise ValueError("replay source names must be unique")
    named_sources = dict(parsed_sources)
    required = decision["sources"]
    missing = sorted(set(required) - set(named_sources))
    if missing:
        raise ValueError(
            f"replay is missing planned sources; required={required}, missing={missing}"
        )
    first = named_sources[required[0]]
    names = sorted(path.name for path in first.glob("*.txt"))
    if not names:
        raise FileNotFoundError(f"no prediction TXT files under {first}")
    for name in required:
        validate_prediction_names(named_sources[name], names)

    output = args.output.expanduser().resolve()
    if decision["method"] == "single":
        replace_directory(first, output)
    elif decision["method"] == "wbf":
        replay_weights = np.asarray(
            decision.get("source_weights", np.ones(len(required))), dtype=np.float64
        )
        fuse_directories(
            [named_sources[name] for name in required],
            names,
            output,
            float(decision["iou"]),
            decision["score_mode"],
            float(decision["score_blend"]),
            float(decision["box_power"]),
            int(decision["max_output"]),
            replay_weights,
        )
    else:
        raise ValueError(f"unknown decision method: {decision['method']}")
    archive = write_archive(output)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "plan": str(plan_path),
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "decision": decision,
        "sources": {
            name: {
                "directory": str(named_sources[name]),
                "prediction_sha256": prediction_fingerprint(named_sources[name], names),
            }
            for name in required
        },
        "images": len(names),
        "output": str(output),
        "archive": str(archive),
        "output_sha256": prediction_fingerprint(output, names),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("--source", action="append", required=True, help="NAME=selection.json")
    search_parser.add_argument("--images", type=Path, required=True)
    search_parser.add_argument("--gt", type=Path, required=True)
    search_parser.add_argument("--output", type=Path, required=True)
    search_parser.add_argument("--num-classes", type=int, default=12)
    search_parser.add_argument("--ious", default="0.55,0.65,0.75,0.85")
    search_parser.add_argument("--score-blends", default="0.25,0.5")
    search_parser.add_argument("--box-powers", default="1,2")
    search_parser.add_argument(
        "--source-weight-policies", default="equal,global_map_squared"
    )
    search_parser.add_argument("--min-sources", type=int, default=2)
    search_parser.add_argument("--max-sources", type=int)
    search_parser.add_argument("--max-output", type=int, default=100)
    search_parser.add_argument("--min-gain", type=float, default=0.002)
    search_parser.set_defaults(function=search)

    replay_parser = subparsers.add_parser("replay")
    replay_parser.add_argument("--plan", type=Path, required=True)
    replay_parser.add_argument("--source", action="append", required=True, help="NAME=prediction_dir")
    replay_parser.add_argument("--output", type=Path, required=True)
    replay_parser.set_defaults(function=replay)

    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
