"""RGB-conditioned independent spatial gates for bounded auxiliary residuals.

Design reference: Chen et al., ECCV 2020, SA-Gate (arXiv:2007.09183).
This is a project-specific implementation, not a reproduction of SA-Gate:
independent sigmoid gates preserve the RGB identity path, and depth validity
and encoding are explicit inputs. See docs/GATED_FUSION.md for attribution.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from mobilenet_auxiliary import FrozenMobileNetPyramid


class GatedMobileNetPyramid(FrozenMobileNetPyramid):
    def __init__(self, modality, checkpoint, gate_channels=16, initial_gate=.1,
                 finetune_from=9, **kwargs):
        self.encoder_tuning = False
        self.active = True
        self.finetune_from = int(finetune_from)
        if not 0 < initial_gate < 1 or not 0 <= self.finetune_from < 12:
            raise ValueError('invalid initial gate or encoder tuning boundary')
        super().__init__(modality, checkpoint, **kwargs)
        self.rgb_reducers = nn.ModuleList()
        self.aux_reducers = nn.ModuleList()
        self.gates = nn.ModuleList()
        extra = int(modality == 'depth')
        for channels in self.channels:
            self.rgb_reducers.append(nn.Sequential(
                nn.Conv2d(256, gate_channels, 1, bias=False),
                nn.GroupNorm(4, gate_channels), nn.SiLU()))
            self.aux_reducers.append(nn.Sequential(
                nn.Conv2d(channels + extra, gate_channels, 1, bias=False),
                nn.GroupNorm(4, gate_channels), nn.SiLU()))
            # Coverage plus JPEG-encoding indicator (zero for IR).
            gate = nn.Sequential(
                nn.Conv2d(2 * gate_channels + 2, gate_channels, 3, padding=1),
                nn.GroupNorm(4, gate_channels), nn.SiLU(),
                nn.Conv2d(gate_channels, 1, 1), nn.Sigmoid())
            nn.init.zeros_(gate[-2].weight)
            nn.init.constant_(gate[-2].bias, math.log(initial_gate / (1-initial_gate)))
            self.gates.append(gate)
        self.last_gates = None
        self.last_gate_maps = None
        self.capture_gate_maps = False
        self.gate_override = None
        self.set_trainable(True)
        self.train(False)

    def set_trainable(self, enabled):
        self.active = bool(enabled)
        self.projections.requires_grad_(enabled)
        for name in ('rgb_reducers', 'aux_reducers', 'gates'):
            if hasattr(self, name):
                getattr(self, name).requires_grad_(enabled)
        self.encoder.requires_grad_(False)
        if enabled and self.encoder_tuning:
            self.encoder[self.finetune_from:].requires_grad_(True)

    def set_encoder_tuning(self, enabled):
        self.encoder_tuning = bool(enabled)
        self.set_trainable(self.active)

    def train(self, mode=True):
        # Small-batch fine tuning never changes pretrained BN running statistics.
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, value, rgb_features, limit, img_metas=None):
        if len(rgb_features) != 5 or not math.isfinite(float(limit)) or limit < 0:
            raise ValueError('expected five levels and a finite nonnegative limit')
        with torch.autocast(device_type=value.device.type, enabled=False):
            encoded, valid = self.prepare_input(value, img_metas)
        features = []
        for index, block in enumerate(self.encoder):
            if self.active and self.encoder_tuning and index >= self.finetune_from:
                encoded = block(encoded)
            else:
                with torch.no_grad():
                    encoded = block(encoded)
            if index in self.output_indices:
                features.append(encoded)
        features.append(F.avg_pool2d(features[-1], 2, 2, ceil_mode=True))
        residuals, ratios, gate_means, maps = [], [], [], []
        with torch.autocast(device_type=value.device.type, enabled=False):
            for feature, rgb, projection, rr, ar, gate_net in zip(
                    features, rgb_features, self.projections, self.rgb_reducers,
                    self.aux_reducers, self.gates):
                feature = feature.float()
                coverage = F.interpolate(valid, size=feature.shape[-2:], mode='area')
                if self.modality == 'depth':
                    feature = torch.cat((feature, coverage), dim=1)
                # Compute gates at the smaller auxiliary resolution.
                rgb_small = F.interpolate(rgb.detach().float(), size=feature.shape[-2:],
                                          mode='bilinear', align_corners=False)
                encoding = torch.zeros_like(coverage)
                if self.modality == 'depth' and img_metas is not None:
                    for index, meta in enumerate(img_metas):
                        if meta.get('depth_encoding') == 'uint8_jpeg':
                            encoding[index].fill_(1.)
                gate = gate_net(torch.cat((rr(rgb_small), ar(feature), coverage, encoding), 1))
                if self.gate_override is not None:
                    if not 0 <= float(self.gate_override) <= 1:
                        raise ValueError('gate override must be in [0,1]')
                    gate = torch.full_like(gate, float(self.gate_override))
                gate = F.interpolate(gate, size=rgb.shape[-2:], mode='bilinear', align_corners=False)
                output_valid = F.interpolate(valid, size=rgb.shape[-2:], mode='nearest')
                gate = gate * output_valid
                raw = F.interpolate(projection(feature), size=rgb.shape[-2:],
                                    mode='bilinear', align_corners=False) * output_valid
                rgb_rms = rgb.detach().float().square().mean((1,2,3), keepdim=True).sqrt()
                raw_rms = raw.square().mean((1,2,3), keepdim=True).clamp_min(1e-24).sqrt()
                # Bound BEFORE gating; never amplify a suppressed residual again.
                bounded = raw * (float(limit) * rgb_rms / raw_rms).clamp(max=1.)
                residual = bounded * gate
                ratio = residual.detach().square().mean((1,2,3)).sqrt() / rgb_rms.flatten().clamp_min(1e-12)
                residuals.append(residual)
                ratios.append(ratio)
                gate_means.append(gate.detach().sum((1,2,3)) / output_valid.sum((1,2,3)).clamp_min(1))
                if self.capture_gate_maps:
                    maps.append(gate.detach().cpu())
        self.last_gates = torch.stack(gate_means, 1)
        self.last_gate_maps = maps if self.capture_gate_maps else None
        return residuals, torch.stack(ratios, 1)
