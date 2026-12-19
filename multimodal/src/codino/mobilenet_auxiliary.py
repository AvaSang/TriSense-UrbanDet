"""Frozen RGB-pretrained encoders with trainable, initially zero SFP adapters."""
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


WEIGHT_URL = 'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth'
WEIGHT_SHA256 = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'


class FrozenMobileNetPyramid(nn.Module):
    channels = (16, 24, 48, 96, 96)
    output_indices = (1, 3, 8, 11)

    def __init__(self, modality, checkpoint, input_scale=.5,
                 ir_mean=.44399784953621363, ir_std=.2359872017434608):
        super().__init__()
        if modality not in ('ir', 'depth'):
            raise ValueError(modality)
        if not 0 < input_scale <= 1 or not math.isfinite(input_scale):
            raise ValueError('input_scale must be in (0, 1]')
        if not math.isfinite(ir_mean) or not math.isfinite(ir_std) or ir_std <= 0:
            raise ValueError('invalid infrared statistics')
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f'prepare the official MobileNet weights first: {path}')
        with path.open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != WEIGHT_SHA256:
            raise ValueError(f'official MobileNet checkpoint checksum mismatch: {path}')
        from torchvision.models import mobilenet_v3_small
        network = mobilenet_v3_small(weights=None)
        network.load_state_dict(torch.load(path, map_location='cpu'), strict=True)
        self.encoder = network.features[:12]
        self.modality = modality
        self.input_scale = float(input_scale)
        self.ir_mean, self.ir_std = float(ir_mean), float(ir_std)
        self.register_buffer('image_mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        extra = int(modality == 'depth')
        self.projections = nn.ModuleList(nn.Conv2d(c + extra, 256, 1, bias=False)
                                         for c in self.channels)
        # No multiplicative zero gate: only the last connection starts at zero.
        self.reset_projections()
        self.set_trainable(True)
        self.train(False)

    def reset_projections(self):
        for projection in self.projections:
            nn.init.zeros_(projection.weight)

    def set_trainable(self, enabled):
        self.projections.requires_grad_(enabled)
        self.encoder.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @staticmethod
    def spatial_mask(value, img_metas):
        mask = value.new_ones((value.shape[0], 1, *value.shape[-2:]), dtype=torch.float32)
        if img_metas is not None:
            if len(img_metas) != value.shape[0]:
                raise ValueError('metadata batch size mismatch')
            for index, meta in enumerate(img_metas):
                height, width = meta['img_shape'][:2]
                if not 0 < height <= value.shape[-2] or not 0 < width <= value.shape[-1]:
                    raise ValueError('invalid unpadded image shape')
                mask[index, :, height:, :] = 0
                mask[index, :, :, width:] = 0
        return mask

    def prepare_input(self, value, img_metas=None):
        expected = 1 if self.modality == 'ir' else 2
        if value.ndim != 4 or value.shape[1] != expected:
            raise ValueError(f'{self.modality} expects {expected} packed channels')
        valid = self.spatial_mask(value, img_metas)
        if self.modality == 'ir':
            plane = (value.float() * self.ir_std + self.ir_mean).clamp(0, 1)
        else:
            valid = valid * (value[:, 1:2] > .5).float()
            # uint16 PNG and uint8 JPEG retain their loader-defined encodings.
            # This RGB transfer input does not pretend that JPEG values are mm.
            plane = value[:, :1].float().clamp(0, 1)
        size = tuple(max(1, int(round(s * self.input_scale))) for s in value.shape[-2:])
        if size != value.shape[-2:]:
            def resize(x):
                return F.interpolate(x, size=size, mode='bilinear',
                                     align_corners=False, antialias=True)
            coverage = resize(valid)
            plane = resize(plane * valid) / coverage.clamp_min(1e-6)
            input_valid = F.interpolate(valid, size=size, mode='nearest')
        else:
            input_valid = valid
        normalized = (plane.expand(-1, 3, -1, -1) - self.image_mean) / self.image_std
        # Padding and invalid depth are neutral in normalized input space.
        return normalized * input_valid, valid

    def forward(self, value, rgb_features, limit, img_metas=None):
        if len(rgb_features) != 5 or not math.isfinite(float(limit)) or limit < 0:
            raise ValueError('expected five RGB levels and a finite nonnegative limit')
        with torch.no_grad():
            # Normalize and resize in FP32 even when the detector uses autocast.
            with torch.autocast(device_type=value.device.type, enabled=False):
                encoded, valid = self.prepare_input(value, img_metas)
            features = []
            for index, block in enumerate(self.encoder):
                encoded = block(encoded)
                if index in self.output_indices:
                    features.append(encoded)
            features.append(F.avg_pool2d(features[-1], 2, 2, ceil_mode=True))
        residuals, ratios = [], []
        # Projection, masking, interpolation and the actual bound are FP32.
        with torch.autocast(device_type=value.device.type, enabled=False):
            for feature, rgb, projection in zip(features, rgb_features, self.projections):
                feature = feature.float()
                if self.modality == 'depth':
                    coverage = F.interpolate(valid, size=feature.shape[-2:], mode='area')
                    feature = torch.cat((feature, coverage), dim=1)
                raw = projection(feature)
                raw = F.interpolate(raw, size=rgb.shape[-2:], mode='bilinear', align_corners=False)
                output_valid = F.interpolate(valid, size=rgb.shape[-2:], mode='nearest')
                raw = raw * output_valid
                rgb_rms = rgb.detach().float().square().mean((1, 2, 3), keepdim=True).sqrt()
                raw_rms = raw.square().mean((1, 2, 3), keepdim=True).clamp_min(1e-24).sqrt()
                gain = (float(limit) * rgb_rms / raw_rms).clamp(max=1.)
                bounded = raw * gain
                ratio = bounded.detach().square().mean((1, 2, 3)).sqrt() / rgb_rms.flatten().clamp_min(1e-12)
                residuals.append(bounded)
                ratios.append(ratio)
        return residuals, torch.stack(ratios, dim=1)
