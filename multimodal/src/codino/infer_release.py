"""Two-scale gated inference followed by explicit confidence filtering."""
import argparse
from pathlib import Path
from runtime import setup
from train import require_reservation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True, help='Absolute RGB paths, one per line')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--confidence', type=float, required=True)
    parser.add_argument('--expected-images', type=int, default=1000)
    a = parser.parse_args()
    if not 0 <= a.confidence <= 1 or a.expected_images <= 0:
        raise ValueError('Invalid confidence or image count')
    if a.output.exists():
        raise FileExistsError(a.output)
    paths = [Path(p) for p in a.images.read_text().splitlines() if p.strip()]
    if len(paths) != a.expected_images or any(not p.is_absolute() or not p.is_file() for p in paths):
        raise ValueError('Manifest must contain the expected number of existing absolute paths')
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError('Duplicate image stems')
    require_reservation()
    setup()
    from evaluate import infer_views
    from export_submission import export
    predictions = infer_views(a.checkpoint, a.images, a.output / 'raw', config_path=a.config)
    report = export(predictions, a.output / 'submission', confidence=a.confidence,
                    expected_images=a.expected_images)
    print(report)


if __name__ == '__main__':
    main()
