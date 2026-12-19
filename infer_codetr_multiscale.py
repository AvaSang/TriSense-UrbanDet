#!/usr/bin/env python3
"""Replay the selected Co-DETR same-checkpoint multiscale plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from infer_codetr_submit import infer, resolve_images, sha256


ROOT = Path(__file__).resolve().parent
RAW_MAX_DET = 300


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--images", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--require-planned-weights", action="store_true")
    args = parser.parse_args()

    weights = args.weights.resolve(strict=True)
    weights_sha = sha256(weights)
    plan_path = args.plan.resolve(strict=True)
    plan = json.loads(plan_path.read_text())
    config = args.config.resolve(strict=True)
    image_paths = resolve_images(args.source, args.images)
    output = args.output.expanduser().resolve()
    if output.exists() or Path(str(output) + "_sanitized").exists() or Path(str(output) + "_sanitized.zip").exists():
        raise FileExistsError("Use a fresh output path; existing predictions are never overwritten")
    source_specs = {row["name"]: row for row in plan["sources"]}
    required_names = plan["decision"]["sources"]
    if not required_names or any(name not in source_specs for name in required_names):
        raise ValueError("multiscale plan has invalid required sources")
    planned_weight_hashes = {
        source_specs[name]["weights_sha256"] for name in required_names
    }
    if len(planned_weight_hashes) != 1:
        raise ValueError("multiscale plan sources do not share one checkpoint")
    if args.require_planned_weights and weights_sha not in planned_weight_hashes:
        raise RuntimeError("deployment checkpoint hash disagrees with grouped plan")

    replay_sources: list[tuple[str, Path]] = []
    for name in required_names:
        source_spec = source_specs[name]
        resolution = source_spec["inference_resolution"]
        if not isinstance(resolution, list) or len(resolution) != 2:
            raise ValueError(f"plan source {name} has invalid resolution")
        width, height = (int(value) for value in resolution)
        prediction_dir = output / "sources" / name / "predictions"
        if prediction_dir.parent.exists():
            raise FileExistsError(prediction_dir.parent)
        prediction_dir.parent.mkdir(parents=True)
        infer(
            config,
            weights,
            image_paths,
            prediction_dir,
            args.device,
            0.001,
            RAW_MAX_DET,
            (width, height),
        )
        replay_sources.append((name, prediction_dir))

    selected = output / "selected_predictions"
    command = [
        sys.executable,
        str(ROOT / "global_wbf_pipeline.py"),
        "replay",
        "--plan",
        str(plan_path),
    ]
    for name, prediction_dir in replay_sources:
        command.extend(["--source", f"{name}={prediction_dir}"])
    command.extend(["--output", str(selected)])
    subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "sanitize_submission.py"),
            "--input",
            str(selected),
            "--output",
            str(output) + "_sanitized",
        ],
        cwd=ROOT,
        check=True,
    )
    metadata = {
        "weights": str(weights),
        "weights_sha256": weights_sha,
        "planned_weights_sha256": sorted(planned_weight_hashes),
        "plan": str(plan_path),
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "config": str(config),
        "decision": plan["decision"],
        "sources": [
            {"name": name, "prediction_dir": str(path)}
            for name, path in replay_sources
        ],
        "images": len(image_paths),
        "selected": str(selected),
        "archive": str(output) + "_sanitized.zip",
    }
    (output / "deployment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
