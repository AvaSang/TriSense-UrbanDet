#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RELEASE_ROOT="$PWD"
CODETR="$RELEASE_ROOT/third_party/Co-DETR"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$RELEASE_ROOT/codetr_compat:$CODETR${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export OMP_NUM_THREADS=1
STAGE="${1:?Usage: bash scripts/train.sh 13|15 NEW_WORK_DIR}"
WORK_DIR="${2:?Provide an explicit work directory}"
CONFIG=codetr_configs/co_dino_vitl_coco_aic_clean_allrefit.py
EXTRA=()
if [[ "$STAGE" == 13 ]]; then
  [[ ! -e "$WORK_DIR" ]] || { echo 'Stage 13 requires a fresh work directory' >&2; exit 2; }
elif [[ "$STAGE" == 15 ]]; then
  CONFIG=codetr_configs/co_dino_vitl_coco_aic_clean_allrefit_e15_extension.py
  [[ -f "$WORK_DIR/epoch_13.pth" ]] || { echo 'Missing epoch 13 checkpoint' >&2; exit 2; }
  [[ ! -e "$WORK_DIR/epoch_14.pth" && ! -e "$WORK_DIR/epoch_15.pth" ]] || { echo 'Continuation already started; use a separate recovery command' >&2; exit 2; }
  EXTRA=(--resume-from "$WORK_DIR/epoch_13.pth")
else
  echo 'Stage must be 13 or 15' >&2; exit 2
fi
# Four GPUs are part of the historical recipe; choose the devices explicitly.
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to four available GPU IDs}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
[[ ${#GPU_IDS[@]} == 4 ]] || { echo 'Historical recipe requires four GPUs' >&2; exit 2; }
"$PYTHON" -m torch.distributed.launch --nproc_per_node=4 \
  --master_port="${MASTER_PORT:-29641}" --use_env \
  "$CODETR/tools/train.py" "$CONFIG" --launcher pytorch \
  --work-dir "$WORK_DIR" --seed 20261641 --no-validate \
  "${EXTRA[@]}" --cfg-options auto_resume=False
