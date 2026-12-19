"""Project paths and the fixed MMCV compatibility shim used by all three models."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT.parent / 'third_party/Co-DETR'
BASELINE = ROOT.parent
DATASET = ROOT / 'datasets/train_2000'
DATA = ROOT / 'datasets/derived/codino_legacy'
SPLITS = ROOT / 'datasets/splits/codino'
HANDOFF = SPLITS  # Kept for original module import compatibility.
CONFIGS = ROOT / 'configs/codino'
RUNS = ROOT / 'output/runs'
EVALUATION = ROOT / 'output/evaluation'
WEIGHTS_ROOT = ROOT / 'weights'
WEIGHTS = WEIGHTS_ROOT / 'rgb_epoch15/epoch_15.pth'
WEIGHTS_SHA = '32159247b74e4a5b808d8b7f249604af4d303257463db29d12b74c591d60e96c'
QUICK_WEIGHTS = WEIGHTS_ROOT / 'quick_cnn/model.pth'
SCHEME_WEIGHTS = WEIGHTS_ROOT / 'scheme_a/model.pth'
MOBILENET_WEIGHTS = WEIGHTS_ROOT / 'pretrained/mobilenet_v3_small-047dcff4.pth'
BASELINE_PROVENANCE = dict(rgb_checkpoint_training_unique_images=2000,
    auxiliary_training_unique_images=1600, auxiliary_balanced_entries=2623,
    evaluation_unique_images=400,
    evaluation_role='diagnostic: RGB checkpoint was trained on these images; auxiliary branches were not',
    independent_heldout_validation=False)


def setup():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    if str(BASELINE) not in sys.path:
        sys.path.append(str(BASELINE))
    import mmcv
    if mmcv.__version__ == '1.7.2':
        mmcv.__version__ = '1.7.0'
    import projects  # noqa: F401
    import multimodal  # noqa: F401


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)
