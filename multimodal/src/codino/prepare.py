"""Rebuild annotations without changing split membership or repetitions."""
from runtime import DATA, CONFIGS, RUNS, EVALUATION, DATASET, SPLITS, MOBILENET_WEIGHTS, SCHEME_WEIGHTS, QUICK_WEIGHTS
import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np
from runtime import ROOT, HANDOFF, BASELINE, DATASET, sha256, write_json
import sys
sys.path.append(str(BASELINE))
from prepare_aic_coco import convert_manifest


def index_directory(directory):
    index = {}
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        if path.stem in index:
            raise ValueError(f'duplicate stem: {path}')
        index[path.stem] = path.resolve()
    return index


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--depth-max-mm', type=float, default=10000.)
    args = parser.parse_args()
    if args.depth_max_mm <= 0:
        raise ValueError('depth maximum must be positive')
    indices = {kind: index_directory(DATASET / kind) for kind in ('visible', 'infrared', 'depth')}
    manifests = {}
    provenance = {}
    for name, original_name in (('train', 'train.txt'), ('val', 'val.txt'), ('train_balanced', 'train_balanced_t300_r8.txt')):
        original = SPLITS / original_name
        stems = [Path(p).stem for p in original.read_text().splitlines() if p.strip()]
        manifests[name] = stems
        paths = [indices['visible'][stem] for stem in stems]
        output = DATA / f'{name}.txt'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(''.join(str(p) + '\n' for p in paths))
        coco, report = convert_manifest(output, DATASET / 'labels_clean_new_20260831')
        annotation = DATA / f'{name}.json'
        write_json(annotation, coco)
        provenance[name] = dict(report, original=str(original), original_sha256=sha256(original), annotation_sha256=sha256(annotation))
    train, val = set(manifests['train']), set(manifests['val'])
    assert len(train) == 1600 and len(val) == 400 and not train & val
    assert len(manifests['train_balanced']) == 2623 and set(manifests['train_balanced']) == train
    assert train | val == set(indices['visible'])
    count, total, squares = 0, 0., 0.
    encodings = collections.Counter()
    label_digest = __import__('hashlib').sha256()
    for stem in sorted(train | val):
        rgb = cv2.imread(str(indices['visible'][stem]), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(indices['infrared'][stem]), cv2.IMREAD_GRAYSCALE)
        depth = cv2.imread(str(indices['depth'][stem]), cv2.IMREAD_UNCHANGED)
        if any(value is None for value in (rgb, ir, depth)) or ir.shape != rgb.shape[:2] or depth.shape[:2] != rgb.shape[:2]:
            raise ValueError(f'modalities not aligned: {stem}')
        suffix = indices['depth'][stem].suffix.lower()
        encoding = 'millimetres_uint16' if depth.dtype == np.uint16 and depth.ndim == 2 and suffix == '.png' else 'relative_uint8' if depth.dtype == np.uint8 and suffix in ('.jpg', '.jpeg') else None
        if encoding is None:
            raise ValueError(f'unsupported depth: {stem}, {depth.dtype}, {suffix}')
        encodings[encoding] += 1
        label_digest.update(stem.encode())
        label_digest.update((DATASET / 'labels_clean_new_20260831' / f'{stem}.txt').read_bytes())
        if stem in train:
            value = ir.astype(np.float64) / 255.
            count += value.size
            total += value.sum()
            squares += np.square(value).sum()
    mean = total / count
    statistics = dict(ir_mean=mean, ir_std=max((squares/count - mean**2)**.5, 1e-6),
                      ir_pixels=count, statistics_split='unique train only', depth_max_mm=args.depth_max_mm,
                      depth_invalid_uint16=[0, 65535], depth_relative_invalid_uint8=[0],
                      depth_encodings=dict(encodings), labels_sha256=label_digest.hexdigest())
    write_json(DATA / 'statistics.json', statistics)
    write_json(DATA / 'conversion_report.json', dict(manifests=provenance, statistics=statistics))
    print(json.dumps(statistics, indent=2))

if __name__ == '__main__':
    main()
