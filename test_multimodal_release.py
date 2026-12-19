"""CPU-only archival identity, schedule and dependency checks (not GPU tests)."""
import ast
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent / 'multimodal'


def test_core_matches_archived_sources():
    provenance = json.loads((ROOT / 'source_provenance.json').read_text())
    for name, expected in provenance['core_sha256'].items():
        assert hashlib.sha256((ROOT / 'src/codino' / name).read_bytes()).hexdigest() == expected


def test_stage_schedule():
    tree = ast.parse((ROOT / 'src/codino/train_gated.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'stage_for_epoch')
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<stage>', 'exec'), namespace)
    stage = namespace['stage_for_epoch']
    assert [stage(i)[0] for i in range(1, 13)] == ['ir']*3 + ['depth']*3 + ['joint']*6
    assert stage(7) == ('joint', 1)
    for invalid in (0, 13):
        with pytest.raises(ValueError):
            stage(invalid)


def test_config_inheritance_and_syntax():
    for path in ROOT.rglob('*.py'):
        tree = ast.parse(path.read_text(), filename=str(path))
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_base_' for t in n.targets):
                bases = ast.literal_eval(n.value)
                for base in [bases] if isinstance(bases, str) else bases:
                    assert (path.parent / base).is_file()


def test_rgb_checkpoint_and_movable_paths():
    import importlib.util
    path = ROOT / 'src/codino/runtime.py'
    spec = importlib.util.spec_from_file_location('multimodal_runtime_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.WEIGHTS.name == 'epoch_15.pth'
    assert module.WEIGHTS_SHA == '32159247b74e4a5b808d8b7f249604af4d303257463db29d12b74c591d60e96c'
    assert module.BASELINE == ROOT.parent
    assert module.VENDOR == ROOT.parent / 'third_party/Co-DETR'
    assert module.BASELINE_PROVENANCE['independent_heldout_validation'] is False
