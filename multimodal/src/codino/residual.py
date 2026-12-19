"""Small auxiliary pyramids and per-sample, per-level FP32 RMS bounds."""
import torch
from torch import nn
from torch.nn import functional as F


class AuxiliaryPyramid(nn.Module):
    def __init__(self, in_channels, widths=(16, 32, 48, 64, 80, 96)):
        super().__init__()
        blocks = []
        for width in widths:
            blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, width, 3, stride=2, padding=1),
                nn.GroupNorm(8, width), nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1),
                nn.GroupNorm(8, width), nn.GELU()))
            in_channels = width
        self.blocks = nn.ModuleList(blocks)
        self.projections = nn.ModuleList(nn.Conv2d(w, 256, 1) for w in widths[1:])
        self.gate_logits = nn.Parameter(torch.zeros(5))
        self.reset_projections()

    def reset_projections(self):
        for projection in self.projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, value, rgb_features, limit):
        features = []
        for index, block in enumerate(self.blocks):
            value = block(value)
            if index:
                features.append(value)
        residuals, ratios = [], []
        for index, (feature, rgb, projection) in enumerate(zip(features, rgb_features, self.projections)):
            feature = F.interpolate(feature, rgb.shape[-2:], mode='bilinear', align_corners=False)
            raw = projection(feature)
            # Disable autocast explicitly: output size cannot defeat the bound.
            with torch.autocast(device_type=raw.device.type, enabled=False):
                raw = raw.float() * self.gate_logits[index].float().sigmoid()
                rgb_rms = rgb.detach().float().square().mean((1, 2, 3), keepdim=True).sqrt()
                raw_rms = raw.square().mean((1, 2, 3), keepdim=True).clamp_min(1e-24).sqrt()
                gain = (float(limit) * rgb_rms / raw_rms).clamp(max=1.)
                bounded = raw * gain
                ratio = bounded.detach().square().mean((1, 2, 3)).sqrt() / rgb_rms.flatten().clamp_min(1e-12)
            residuals.append(bounded)
            ratios.append(ratio)
        return residuals, torch.stack(ratios, dim=1)
