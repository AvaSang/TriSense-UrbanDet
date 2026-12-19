"""Prepare full-data COCO annotations without publishing private labels."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_aic_coco import convert_manifest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--balanced-manifest', type=Path, required=True,
                        help='Private historical ordered manifest; basenames are relocated')
    parser.add_argument('--output', type=Path, default=Path('data/annotations'))
    args = parser.parse_args()
    paths = [args.images.resolve() / Path(line).name
             for line in args.balanced_manifest.read_text().splitlines() if line.strip()]
    if len(paths) != 3268 or len(set(paths)) != 2000:
        raise ValueError('Historical recipe requires 3268 entries / 2000 unique images')
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    manifest = args.output / 'balanced.txt'
    manifest.write_text(''.join(str(p) + '\n' for p in paths))
    coco, report = convert_manifest(manifest, args.labels.resolve())
    if len(coco['annotations']) != 28125:
        raise ValueError('Expected 28125 box exposures; check label version and manifest')
    write_json(args.output / 'all_balanced.json', coco)
    write_json(args.output / 'conversion_report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
