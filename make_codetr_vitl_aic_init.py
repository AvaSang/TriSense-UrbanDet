#!/usr/bin/env python3
"""Map the official Co-DINO ViT-L COCO checkpoint to the 12 AIC classes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from make_codetr_swinl_aic_init import (
    AIC_NAMES,
    AIC_TO_COCO_NAMES,
    map_class_rows,
    sha256,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "weight/codetr/co_dino_5scale_vit_large_coco.pth"
DEFAULT_OUTPUT = ROOT / "weight/codetr/co_dino_5scale_vit_large_coco_aic12.pth"


def adapt_state_dict(
    state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], list[str]]:
    # The official ViT-L checkpoint was saved after the EMA hook's epoch-end
    # swap.  Consequently the ordinary model keys already contain the EMA
    # weights used for validation, while ``ema_*`` holds the displaced online
    # weights as flat hook buffers.  They are not model parameters and would be
    # silently ignored by MMCV's non-strict loader, so omit them explicitly.
    mapped = {key: value for key, value in state.items() if not key.startswith("ema_")}
    changed: list[str] = []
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
        raise KeyError(f"missing Co-DINO ViT-L tensors: {missing}")
    for key in query_keys + sigmoid_keys:
        mapped[key] = map_class_rows(state[key])
        changed.append(key)
    for key in softmax_keys:
        mapped[key] = map_class_rows(state[key], include_background=True)
        changed.append(key)
    # The official ViT-L ROI regressor is class-agnostic (four rows), unlike
    # the Swin-L Objects365-to-COCO checkpoint's 80-class regressor. Preserve it
    # byte-exactly and fail closed if an unexpected representation is supplied.
    for key in regression_keys:
        if state[key].shape[0] != 4:
            raise ValueError(
                f"expected class-agnostic four-row ViT-L regressor for {key}, "
                f"got {tuple(state[key].shape)}"
            )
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
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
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
                "roi_box_regressor": "class_agnostic_preserved_byte_exact",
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
        "ema_shadow_tensors_removed": sum(
            key.startswith("ema_") for key in state
        ),
        "mapped_tensors": len(changed),
        "mapped_tensor_names": changed,
        "class_agnostic_regression_tensors": regression_keys_for_report(),
        "mapping": AIC_TO_COCO_NAMES,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def regression_keys_for_report() -> list[str]:
    return [
        "roi_head.0.bbox_head.fc_reg.weight",
        "roi_head.0.bbox_head.fc_reg.bias",
    ]


if __name__ == "__main__":
    main()
