"""Fixed two-scale WBF, modality controls, official AP, and submission export."""
from runtime import DATA, CONFIGS, RUNS, EVALUATION, DATASET, SPLITS, MOBILENET_WEIGHTS, SCHEME_WEIGHTS, QUICK_WEIGHTS
import argparse
import copy
import hashlib
import json
import random
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from runtime import ROOT, BASELINE, HANDOFF, WEIGHTS, BASELINE_PROVENANCE, setup, sha256, write_json
from train import require_reservation, apply_gpu_budget


def infer_views(checkpoint, manifest, output, mode='full', factor=1., rgb_original=False, config_path=None):
    setup()
    apply_gpu_budget()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    from mmcv import Config
    from mmdet.apis import init_detector, inference_detector
    from multimodal import strict_load, modality_path, rgb_only_config
    from infer_codetr_submit import result_rows
    from fuse_predictions_wbf import fuse, read
    paths = [Path(p) for p in Path(manifest).read_text().splitlines() if p.strip()]
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError('evaluation manifest must have unique stems')
    cfg = Config.fromfile(str(config_path or CONFIGS / 'quick_cnn_train.py'))
    if rgb_original:
        cfg = rgb_only_config(cfg)
    else:
        cfg.model.ir_limit *= factor
        cfg.model.depth_limit *= factor
        if mode.startswith('shuffle_'):
            donor = paths[1:] + paths[:1]  # deterministic derangement, no self-pairs
            if mode == 'shuffle_depth' and cfg.model.get('auxiliary_kind') in ('mobilenet_v3_small', 'gated_mobilenet_v3_small'):
                groups = {}
                for path in paths:
                    encoding = modality_path(path, 'depth').suffix.lower()
                    groups.setdefault(encoding, []).append(path)
                if any(len(group) < 2 for group in groups.values()):
                    raise ValueError('depth shuffle needs at least two images per encoding')
                mapping = {path: other for group in groups.values()
                           for path, other in zip(group, group[1:] + group[:1])}
                donor = [mapping[path] for path in paths]
            cfg.data.test.pipeline[0][mode.replace('shuffle_', '') + '_permutation'] = {p.stem: str(d) for p, d in zip(paths, donor)}
    model = init_detector(cfg, checkpoint=None, device='cuda:0')
    strict_load(model, checkpoint, allow_aux_missing=checkpoint == WEIGHTS and not rgb_original)
    from eval_attention import enable_chunked_rgb_attention
    attention_blocks = enable_chunked_rgb_attention(model)
    model.eval()
    if not rgb_original:
        model.enabled = {'rgb': (False, False), 'ir': (True, False), 'depth': (False, True)}.get(mode, (True, True))
    directories, amplitudes = [], {'ir': [], 'depth': []}
    fingerprints = {}
    for width, height in ((1536, 960), (2048, 1280)):
        model.cfg.data.test.pipeline[1].img_scale = (width, height)
        directory = output / f'{width}x{height}'
        directory.mkdir(parents=True, exist_ok=True)
        directories.append(directory)
        for index, path in enumerate(paths):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            with torch.no_grad():
                result = inference_detector(model, str(path))
            digest = hashlib.sha256()
            for array in result:
                array = np.ascontiguousarray(array)
                digest.update(str((array.shape, array.dtype)).encode())
                digest.update(array.tobytes())
            fingerprints[f'{width}x{height}/{path.stem}'] = digest.hexdigest()
            rows = result_rows(result, image.shape[1], image.shape[0], .001, 300)
            (directory / (path.stem + '.txt')).write_text('\n'.join(rows) + ('\n' if rows else ''))
            if not rgb_original:
                for key, ratios in model.last_ratios.items():
                    amplitudes[key].append(ratios.cpu().numpy())
            if (index+1) % 20 == 0:
                print(f'{mode} x{factor}: {width}x{height} {index+1}/{len(paths)}', flush=True)
    fused = output / 'predictions'
    fused.mkdir(exist_ok=True)
    for path in paths:
        parts = [read(directory / (path.stem+'.txt')) for directory in directories]
        boxes = np.concatenate([p[0] for p in parts])
        scores = np.concatenate([p[1] for p in parts])
        classes = np.concatenate([p[2] for p in parts])
        sources = np.concatenate([np.full(len(p[0]), i, dtype=np.int64) for i, p in enumerate(parts)])
        rows = fuse(boxes, scores, classes, .75, 2, 'mean-all', 2., .5, source_ids=sources, source_weights=np.ones(2), max_output=100)
        lines = []
        for score, class_id, box in rows:
            x1, y1, x2, y2 = np.clip(box, 0, 1)
            if x2 > x1 and y2 > y1 and 0 <= score <= 1:
                lines.append(f'{class_id} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f} {score:.8f}')
        (fused / (path.stem+'.txt')).write_text('\n'.join(lines) + ('\n' if lines else ''))
    stats = {key: dict(mean_by_level=np.concatenate(values).mean(0).tolist(), max_by_level=np.concatenate(values).max(0).tolist()) for key, values in amplitudes.items() if values}
    write_json(output / 'inference.json', dict(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint), mode=mode, factor=factor, images=len(paths), amplitudes=stats, raw_prediction_fingerprints=fingerprints, precision='FP32',query_attention_chunk_size=256,chunked_rgb_attention_blocks=attention_blocks,scales=[[1536,960],[2048,1280]], wbf=dict(iou=.75, score_mode='mean-all', box_power=2., weights=[1,1])))
    del model
    torch.cuda.empty_cache()
    return fused


def compare_predictions(left, right):
    names = {p.name for p in left.glob('*.txt')}
    if names != {p.name for p in right.glob('*.txt')}:
        raise ValueError('prediction filenames disagree')
    changed = sum((left / name).read_bytes() != (right / name).read_bytes() for name in names)
    return dict(changed_images=changed, total_images=len(names), changed_fraction=changed / len(names))


def validate(checkpoint, output, factor=1., original=False, final=False, config_path=None):
    from evaluate_official import evaluate
    modes = ['original_rgb'] if original else ['rgb', 'ir', 'depth', 'full'] + (['shuffle_ir', 'shuffle_depth'] if final else [])
    manifest = DATA / 'val.txt'
    stems = [Path(p).stem for p in manifest.read_text().splitlines()]
    report = dict(checkpoint=str(checkpoint), factor=factor, metrics={}, differences={}, validation_provenance=BASELINE_PROVENANCE)
    for mode in modes:
        directory = output / mode
        pred = infer_views(checkpoint, manifest, directory, mode, factor, original, config_path=config_path)
        report['metrics'][mode] = evaluate(pred, DATASET / 'labels_clean_new_20260831', stems, 12, True, 0.)
        if mode != 'original_rgb' and mode != 'rgb':
            report['differences'][mode+'_vs_rgb'] = compare_predictions(pred, output / 'rgb/predictions')
    if final:
        for mode in ('ir', 'depth', 'shuffle_ir', 'shuffle_depth'):
            report['differences']['full_vs_'+mode] = compare_predictions(output/'full/predictions', output/mode/'predictions')
    write_json(output / 'report.json', report)
    return report


def export_submission(checkpoint, manifest, output, factor, config_path=None):
    from build_sparse_submission_variants import load_texts, parse, keep_top_by_budget, write_variant
    pred = infer_views(checkpoint, manifest, output/'raw', 'full', factor, config_path=config_path)
    if len(list(pred.glob('*.txt'))) != 1000:
        raise ValueError('Phase-2 requires exactly 1000 TXT files')
    # Historical Phase-2 count; does not require distributing the reference ZIP.
    budget = 6338
    candidate = parse(load_texts(pred))
    metadata = write_variant(output/'submission', keep_top_by_budget(candidate, budget), set(candidate))
    # Independent strict format check, including empty files and per-image cap.
    archive = output/'submission.zip'
    with zipfile.ZipFile(archive) as handle:
        names = handle.namelist()
        assert len(names) == 1000 and len(set(names)) == 1000 and all('/' not in n and n.endswith('.txt') for n in names)
        for name in names:
            lines = handle.read(name).decode().splitlines()
            assert len(lines) <= 100
            for line in lines:
                values = list(map(float, line.split()))
                assert len(values) == 6 and np.isfinite(values).all()
                assert values[0].is_integer() and 0 <= values[0] < 12
                assert all(0 <= v <= 1 for v in values[1:]) and values[3] > 0 and values[4] > 0
    write_json(output/'submission_audit.json', dict(metadata, files=1000, max_boxes_per_image=100, budget=budget, sha256=sha256(archive)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=WEIGHTS)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--factor', type=float, default=1.)
    parser.add_argument('--original', action='store_true')
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--submission-manifest', type=Path)
    args = parser.parse_args()
    require_reservation()
    setup()
    if args.submission_manifest:
        export_submission(args.checkpoint, args.submission_manifest, args.output, args.factor, config_path=args.config)
    else:
        validate(args.checkpoint, args.output, args.factor, args.original, args.final, config_path=args.config)

if __name__ == '__main__':
    main()
