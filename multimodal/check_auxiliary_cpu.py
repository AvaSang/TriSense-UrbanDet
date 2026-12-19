"""Optional tensor smoke test using a trusted official MobileNet checkpoint."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src/codino'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    import torch
    from gated_auxiliary import GatedMobileNetPyramid
    torch.set_num_threads(1)
    torch.manual_seed(20261027)
    rgb = [torch.randn(1, 256, s, s) for s in (32, 16, 8, 4, 2)]
    for modality, limit in [('ir', .01), ('depth', .005)]:
        model = GatedMobileNetPyramid(modality, args.checkpoint)
        value = torch.rand(1, 1 if modality == 'ir' else 2, 128, 128)
        if modality == 'depth':
            value[:, 1] = 1
        result, ratios = model(value, rgb, limit)
        assert all(torch.count_nonzero(r) == 0 for r in result)
        sum(r.sum() for r in result).backward()
        assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in model.projections.parameters())
        assert all(p.grad is None for p in model.encoder.parameters())
        with torch.no_grad():
            for p in model.projections.parameters():
                p.normal_(0, .1)
            result, ratios = model(value, rgb, limit)
            assert torch.isfinite(ratios).all() and (ratios <= limit + 1e-6).all()
            assert ratios.max() > 0
            if modality == 'depth':
                value[:, 1] = 0
                result, ratios = model(value, rgb, limit)
                assert all(torch.count_nonzero(r) == 0 for r in result)
        print(f'PASS {modality}: zero-init, adapter gradient, frozen encoder, RMS bound; depth validity checked')


if __name__ == '__main__':
    main()
