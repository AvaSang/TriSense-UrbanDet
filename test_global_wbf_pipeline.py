import json
from argparse import Namespace
from pathlib import Path

import pytest

from evaluate_official import evaluate
from global_wbf_pipeline import (
    parse_named_path,
    replay,
    resolve_validation_source,
    search,
    source_weight_profiles,
)


def test_parse_named_path_rejects_unnamed_value():
    with pytest.raises(ValueError):
        parse_named_path("predictions")


def test_resolve_validation_source_uses_selected_candidate(tmp_path: Path):
    evaluation = tmp_path / "eval" / "candidate"
    (evaluation / "predictions").mkdir(parents=True)
    metrics = evaluation / "metrics.json"
    metrics.write_text(json.dumps({"official_metrics": {"map50_95": 0.42}}))
    selection = tmp_path / "strict_selection.json"
    selection.write_text(
        json.dumps(
            {
                "selected_sha256": "abc",
                "selected_official_map50_95": 0.42,
                "candidates": [
                    {"sha256": "abc", "metrics_path": str(metrics)},
                    {"sha256": "def", "metrics_path": "unused"},
                ],
            }
        )
    )
    resolved = resolve_validation_source("model", selection)
    assert resolved["name"] == "model"
    assert Path(resolved["prediction_dir"]) == evaluation / "predictions"
    assert resolved["weights_sha256"] == "abc"


def test_resolve_validation_source_supports_joint_checkpoint_resolution_selection(
    tmp_path: Path,
):
    evaluation = tmp_path / "eval" / "candidate_res1000"
    (evaluation / "predictions").mkdir(parents=True)
    nms_predictions = evaluation / "nms_iou090" / "predictions"
    nms_predictions.mkdir(parents=True)
    metrics = evaluation / "metrics.json"
    metrics.write_text(json.dumps({"official_metrics": {"map50_95": 0.50}}))
    selection = tmp_path / "strict_selection.json"
    selection.write_text(
        json.dumps(
            {
                "selected_sha256": "abc",
                "selected_resolution": 1000,
                "selected_nms_iou": 0.9,
                "selected_official_map50_95": 0.51,
                "candidates": [
                    {
                        "sha256": "abc",
                        "evaluations": [
                            {
                                "sha256": "abc",
                                "resolution": 880,
                                "metrics_path": "unused",
                            },
                            {
                                "sha256": "abc",
                                "resolution": 1000,
                                "nms_iou": None,
                                "metrics_path": "unused_same_resolution",
                            },
                            {
                                "sha256": "abc",
                                "resolution": 1000,
                                "metrics_path": str(metrics),
                                "nms_iou": 0.9,
                                "prediction_dir": str(nms_predictions),
                                "official_map50_95": 0.51,
                            },
                        ],
                    }
                ],
            }
        )
    )

    resolved = resolve_validation_source("rf", selection)

    assert Path(resolved["prediction_dir"]) == nms_predictions
    assert resolved["inference_resolution"] == 1000
    assert resolved["nms_iou"] == 0.9


def test_resolve_validation_source_supports_selected_multiscale_predictions(
    tmp_path: Path,
):
    predictions = tmp_path / "multiscale" / "predictions"
    predictions.mkdir(parents=True)
    metrics = tmp_path / "multiscale" / "metrics.json"
    metrics.write_text(json.dumps({"accepted": True}))
    selection = tmp_path / "strict_selection.json"
    selection.write_text(
        json.dumps(
            {
                "selected_sha256": "abc",
                "selected_nms_iou": 0.9,
                "selected_official_map50_95": 0.53,
                "selected_prediction_dir": str(predictions),
                "selected_metrics_path": str(metrics),
                "selected_inference": {
                    "method": "multiscale_wbf",
                    "resolutions": [880, 1120],
                },
                "candidates": [{"sha256": "abc", "evaluations": []}],
            }
        )
    )

    resolved = resolve_validation_source("rf", selection)

    assert Path(resolved["prediction_dir"]) == predictions
    assert resolved["inference_method"] == "multiscale_wbf"
    assert resolved["inference_resolution"] == [880, 1120]
    assert resolved["reported_map50_95"] == 0.53


def test_resolve_validation_source_rejects_ambiguous_nested_evaluation(tmp_path: Path):
    selection = tmp_path / "strict_selection.json"
    evaluation = {
        "sha256": "abc",
        "resolution": 1000,
        "metrics_path": "duplicate",
    }
    selection.write_text(
        json.dumps(
            {
                "selected_sha256": "abc",
                "selected_resolution": 1000,
                "selected_official_map50_95": 0.51,
                "candidates": [
                    {"sha256": "abc", "evaluations": [evaluation, evaluation]}
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="expected one selected checkpoint-resolution"):
        resolve_validation_source("rf", selection)


def test_replay_single_copies_exact_files_and_writes_provenance(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("0 0.5 0.5 0.2 0.2 0.9\n")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"decision": {"method": "single", "sources": ["best"]}}))
    output = tmp_path / "output"
    replay(
        Namespace(
            plan=plan,
            source=[f"best={source}"],
            output=output,
        )
    )
    assert (output / "a.txt").read_text() == (source / "a.txt").read_text()
    assert output.with_suffix(".zip").is_file()
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert metadata["decision"]["method"] == "single"
    assert metadata["images"] == 1


def test_replay_requires_every_planned_source(tmp_path: Path):
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps({"decision": {"method": "wbf", "sources": ["a", "b"]}})
    )
    with pytest.raises(ValueError, match="missing planned sources"):
        replay(
            Namespace(
                plan=plan,
                source=[f"a={tmp_path}"],
                output=tmp_path / "out",
            )
        )


def test_replay_ignores_declared_but_unselected_source(tmp_path: Path):
    selected = tmp_path / "selected"
    unused = tmp_path / "unused"
    selected.mkdir()
    unused.mkdir()
    (selected / "a.txt").write_text("0 0.5 0.5 0.2 0.2 0.9\n")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"decision": {"method": "single", "sources": ["a"]}}))
    output = tmp_path / "out"
    replay(
        Namespace(
            plan=plan,
            source=[f"a={selected}", f"unused={unused}"],
            output=output,
        )
    )
    assert (output / "a.txt").is_file()


def test_replay_wbf_uses_the_planned_parameters(tmp_path: Path):
    sources = []
    for name, center in (("left", 0.48), ("right", 0.52)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "a.txt").write_text(f"0 {center} 0.5 0.2 0.2 0.9\n")
        sources.append(f"{name}={directory}")
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "decision": {
                    "method": "wbf",
                    "sources": ["left", "right"],
                    "source_weights": [1.0, 1.0],
                    "iou": 0.5,
                    "score_mode": "blend",
                    "score_blend": 0.5,
                    "box_power": 2.0,
                    "max_output": 100,
                }
            }
        )
    )
    output = tmp_path / "output"

    replay(Namespace(plan=plan, source=sources, output=output))

    rows = (output / "a.txt").read_text().split()
    assert float(rows[1]) == pytest.approx(0.5)
    assert output.with_suffix(".zip").is_file()
    assert json.loads(output.with_suffix(".json").read_text())["images"] == 1


def test_source_weight_profiles_are_global_and_quality_ordered():
    profiles = source_weight_profiles(["weak", "strong"], {"weak": 0.4, "strong": 0.6})
    assert profiles[0] == {"policy": "equal", "weights": [1.0, 1.0]}
    quality = profiles[1]
    assert quality["policy"] == "global_map_squared"
    assert quality["weights"][1] > quality["weights"][0]
    assert sum(quality["weights"]) == pytest.approx(2.0)


def test_source_weight_profiles_can_be_predeclared_as_equal_only():
    profiles = source_weight_profiles(
        ["left", "right"], {"left": 0.4, "right": 0.6}, ["equal"]
    )
    assert profiles == [{"policy": "equal", "weights": [1.0, 1.0]}]


def test_search_selects_global_fusion_only_when_it_beats_single_source(tmp_path: Path):
    images = tmp_path / "images.txt"
    images.write_text("/unused/frame.jpg\n")
    gt = tmp_path / "gt"
    gt.mkdir()
    (gt / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n")

    selections = []
    for name, center in (("left", 0.48), ("right", 0.52)):
        evaluation = tmp_path / name / "eval"
        predictions = evaluation / "predictions"
        predictions.mkdir(parents=True)
        (predictions / "frame.txt").write_text(
            f"0 {center} 0.5 0.2 0.2 0.9\n"
        )
        metrics = evaluate(predictions, gt, ["frame"], 1, True)
        metrics_path = evaluation / "metrics.json"
        metrics_path.write_text(json.dumps({"official_metrics": metrics}))
        selection = tmp_path / name / "strict_selection.json"
        selection.write_text(
            json.dumps(
                {
                    "selected_sha256": name,
                    "selected_official_map50_95": metrics["map50_95"],
                    "candidates": [
                        {
                            "sha256": name,
                            "metrics_path": str(metrics_path),
                        }
                    ],
                }
            )
        )
        selections.append(f"{name}={selection}")

    output = tmp_path / "search"
    search(
        Namespace(
            source=selections,
            images=images,
            gt=gt,
            output=output,
            num_classes=1,
            ious="0.55",
            score_blends="0.25",
            box_powers="1",
            min_sources=2,
            max_sources=2,
            max_output=100,
            min_gain=0.002,
        )
    )
    plan = json.loads((output / "plan.json").read_text())
    assert plan["decision"]["method"] == "wbf"
    assert plan["decision"]["sources"] == ["left", "right"]
    assert plan["decision"]["source_weight_policy"] == "equal"
    assert plan["grid"]["source_weight_policies"] == ["equal", "global_map_squared"]
    assert plan["selected_official_map50_95"] == pytest.approx(1.0)


# Unrelated legacy YOLO queue integration checks are not part of this release.
