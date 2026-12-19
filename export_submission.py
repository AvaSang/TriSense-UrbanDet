"""Export a fixed global budget or confidence threshold, without a reference ZIP."""
import argparse
import json
import math
import zipfile
from pathlib import Path

from build_sparse_submission_variants import load_texts, parse, keep_top_by_budget, write_variant


def export(source, output, budget=None, confidence=None, expected_images=1000):
    source, output = Path(source), Path(output)
    if output.exists() or output.with_suffix('.zip').exists():
        raise FileExistsError(output)
    if (budget is None) == (confidence is None):
        raise ValueError('Specify exactly one of budget/confidence')
    if budget is not None and budget <= 0:
        raise ValueError('budget must be positive')
    if confidence is not None and (not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError('confidence must be finite and in [0,1]')
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or any(Path(n).name != n or not n.endswith('.txt') for n in names):
                raise ValueError('ZIP must contain unique flat TXT files only')
            if archive.testzip() is not None:
                raise ValueError('ZIP CRC failed')
    texts = load_texts(source)
    if len(texts) != expected_images:
        raise ValueError(f'Expected {expected_images} files, found {len(texts)}')
    rows = parse(texts)
    for name, image_rows in rows.items():
        for row in image_rows:
            _, cx, cy, w, h, _ = map(float, row.text.split())
            if not (0 < w <= 1 and 0 < h <= 1
                    and min(cx - w / 2, cy - h / 2) >= -1e-7
                    and max(cx + w / 2, cy + h / 2) <= 1 + 1e-7):
                raise ValueError(f'{name}: invalid normalized box')
    if any(len(r) > 100 for r in rows.values()):
        raise ValueError('Input must already be capped to 100 boxes per image')
    if budget is not None:
        if sum(map(len, rows.values())) < budget:
            raise ValueError('Insufficient candidate boxes for requested budget')
        rows = keep_top_by_budget(rows, budget)
    else:
        rows = {name: [r for r in rs if r.score >= confidence] for name, rs in rows.items()}
    report = write_variant(output, rows, set(texts))
    report.update(global_budget=budget, confidence_threshold=confidence)
    output.with_suffix('.audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--budget', type=int)
    group.add_argument('--confidence', type=float)
    p.add_argument('--expected-images', type=int, default=1000)
    a = p.parse_args()
    print(json.dumps(export(a.input, a.output, a.budget, a.confidence, a.expected_images), indent=2))


if __name__ == '__main__':
    main()
