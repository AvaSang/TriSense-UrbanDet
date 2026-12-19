"""Registered model and aligned MMDetection 2.x pipeline components."""
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from mmcv.parallel import DataContainer
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import DefaultFormatBundle, LoadImageFromFile, Normalize, RandomCrop, Resize
from mmdet.models.builder import DETECTORS
from projects.models.co_detr import CoDETR

from residual import AuxiliaryPyramid


def modality_path(rgb_path, modality):
    rgb_path = Path(rgb_path)
    directory = rgb_path.parent.parent / modality
    matches = [p for p in directory.glob(rgb_path.stem + '.*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    if len(matches) != 1:
        raise ValueError(f'expected one {modality} image for {rgb_path}, found {matches}')
    return matches[0]


def read_auxiliary(rgb_path, statistics, ir_source=None, depth_source=None, return_encoding=False):
    ir = cv2.imread(str(modality_path(ir_source or rgb_path, 'infrared')), cv2.IMREAD_GRAYSCALE)
    depth_path = modality_path(depth_source or rgb_path, 'depth')
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if ir is None or depth is None:
        raise ValueError(f'failed auxiliary image read: {rgb_path}')
    ir = (ir.astype(np.float32) / 255. - statistics['ir_mean']) / statistics['ir_std']
    if depth.dtype == np.uint16 and depth.ndim == 2 and depth_path.suffix.lower() == '.png':
        encoding = 'uint16_png'
        valid = (depth > 0) & (depth < 65535)
        value = np.clip(depth.astype(np.float32) / statistics['depth_max_mm'], 0, 1)
    elif depth.dtype == np.uint8 and depth_path.suffix.lower() in ('.jpg', '.jpeg'):
        encoding = 'uint8_jpeg'
        if depth.ndim == 3:
            depth = cv2.cvtColor(depth, cv2.COLOR_BGR2GRAY)
        valid = depth > 0
        value = depth.astype(np.float32) / 255.
    else:
        raise ValueError(f'unsupported depth encoding: {depth_path}, {depth.dtype}, {depth.shape}')
    value[~valid] = 0
    output = (ir[..., None], value[..., None], valid.astype(np.float32))
    return (*output, encoding) if return_encoding else output


def resize_masked_depth(depth, mask, shape):
    """Resize valid samples without mixing invalid zero into valid depths."""
    plane = depth[..., 0] if depth.ndim == 3 else depth
    weight = mask.astype(np.float32)
    size = tuple(shape[::-1])
    coverage = cv2.resize(weight, size, interpolation=cv2.INTER_LINEAR)
    numerator = cv2.resize(plane * weight, size, interpolation=cv2.INTER_LINEAR)
    resized_mask = cv2.resize(weight, size, interpolation=cv2.INTER_NEAREST)
    value = numerator / np.maximum(coverage, 1e-6)
    value[resized_mask <= .5] = 0
    return value[..., None], resized_mask


def rgb_only_config(config):
    """Build the matching RGB baseline without auxiliary-only metadata."""
    config = copy.deepcopy(config)
    config.model.type = 'CoDETR'
    for key in ('ir_limit', 'depth_limit', 'auxiliary_kind', 'auxiliary_cfg'):
        config.model.pop(key, None)
    config.data.test.pipeline[0] = dict(type='LoadImageFromFile')
    for operation in config.data.test.pipeline[1].transforms:
        if operation.type == 'SharedResize':
            operation.type = 'Resize'
            operation.pop('mask_aware_depth', None)
        elif operation.type == 'NormalizeRGBOnly':
            operation.type = 'Normalize'
        elif operation.type == 'PackAlignedModalities':
            operation.clear()
            operation.update(type='ImageToTensor', keys=['img'])
        elif operation.type == 'Collect' and 'meta_keys' in operation:
            operation.meta_keys = tuple(key for key in operation.meta_keys if key != 'depth_encoding')
    return config


@PIPELINES.register_module()
class LoadAlignedModalities(LoadImageFromFile):
    def __init__(self, statistics, ir_permutation=None, depth_permutation=None,
                 mask_aware_depth=False, **kwargs):
        super().__init__(**kwargs)
        self.statistics = json.loads(Path(statistics).read_text())
        self.ir_permutation = ir_permutation or {}
        self.depth_permutation = depth_permutation or {}
        self.mask_aware_depth = mask_aware_depth

    def __call__(self, results):
        results = super().__call__(results)
        stem = Path(results['filename']).stem
        ir, depth, mask, encoding = read_auxiliary(results['filename'], self.statistics,
                                        self.ir_permutation.get(stem), self.depth_permutation.get(stem),
                                        return_encoding=True)
        # Shuffled controls can mix native resolutions; resize donors only.
        shape = results['img'].shape[:2]
        if stem in self.ir_permutation and ir.shape[:2] != shape:
            ir = cv2.resize(ir, shape[::-1], interpolation=cv2.INTER_LINEAR)[..., None]
        if stem in self.depth_permutation and depth.shape[:2] != shape:
            if self.mask_aware_depth:
                depth, mask = resize_masked_depth(depth, mask, shape)
            else:
                depth = cv2.resize(depth, shape[::-1], interpolation=cv2.INTER_LINEAR)[..., None]
                mask = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST)
        if any(a.shape[:2] != results['img'].shape[:2] for a in (ir, depth, mask)):
            raise ValueError(f'unaligned modalities: {results["filename"]}')
        results.update(ir=ir, depth_value=depth, depth_mask=mask, depth_encoding=encoding)
        results['img_fields'] = ['img', 'ir', 'depth_value']
        results['seg_fields'] = results.get('seg_fields', []) + ['depth_mask']
        return results


@PIPELINES.register_module()
class SharedResize(Resize):
    def __init__(self, mask_aware_depth=False, **kwargs):
        super().__init__(**kwargs)
        self.mask_aware_depth = mask_aware_depth

    def __call__(self, results):
        if self.mask_aware_depth:
            depth, mask = results['depth_value'].copy(), results['depth_mask'].copy()
        results = super().__call__(results)
        if self.mask_aware_depth:
            results['depth_value'], results['depth_mask'] = resize_masked_depth(
                depth, mask, results['img'].shape[:2])
        for key in ('ir', 'depth_value'):
            if results[key].ndim == 2:
                results[key] = results[key][..., None]
        results['img_shape'] = results['img'].shape
        return results


@PIPELINES.register_module()
class SharedRandomCrop(RandomCrop):
    def _crop_data(self, results, crop_size, allow_negative_crop):
        fields = results['img_fields']
        results['img'] = np.concatenate([results['img'], results.pop('ir'), results.pop('depth_value')], axis=2)
        results['img_fields'] = ['img']
        results = super()._crop_data(results, crop_size, allow_negative_crop)
        if results is None:
            return None
        packed = results['img']
        results.update(img=packed[..., :3], ir=packed[..., 3:4], depth_value=packed[..., 4:5])
        results['img_fields'] = fields
        results['img_shape'] = results['img'].shape
        return results


@PIPELINES.register_module()
class NormalizeRGBOnly(Normalize):
    def __call__(self, results):
        fields = results['img_fields']
        results['img_fields'] = ['img']
        results = super().__call__(results)
        results['img_fields'] = fields
        return results


@PIPELINES.register_module()
class PackAlignedModalities(DefaultFormatBundle):
    def __call__(self, results):
        def plane(value):
            return value[..., None] if value.ndim == 2 else value
        # Geometry metadata stays RGB-shaped. Backbone receives only [:, :3].
        mask = (results.pop('depth_mask') > .5).astype(np.float32)
        depth = plane(results.pop('depth_value')) * mask[..., None]
        for key in ('img_shape', 'pad_shape'):
            if key in results:
                results[key] = (*results[key][:2], 3)
        results['img'] = np.concatenate((results['img'], plane(results.pop('ir')), depth, mask[..., None]), axis=2)
        return super().__call__(results)


@DETECTORS.register_module()
class ResidualCoDINO(CoDETR):
    def __init__(self, ir_limit=.01, depth_limit=.005, auxiliary_kind='cnn',
                 auxiliary_cfg=None, **kwargs):
        super().__init__(**kwargs)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.auxiliary_kind = auxiliary_kind
        if auxiliary_kind == 'cnn':
            if auxiliary_cfg:
                raise ValueError('auxiliary_cfg is only supported for mobilenet_v3_small')
            self.ir_branch = AuxiliaryPyramid(1)
            self.depth_branch = AuxiliaryPyramid(2)
        elif auxiliary_kind == 'mobilenet_v3_small':
            from mobilenet_auxiliary import FrozenMobileNetPyramid
            self.ir_branch = FrozenMobileNetPyramid('ir', **(auxiliary_cfg or {}))
            self.depth_branch = FrozenMobileNetPyramid('depth', **(auxiliary_cfg or {}))
        elif auxiliary_kind == 'gated_mobilenet_v3_small':
            from gated_auxiliary import GatedMobileNetPyramid
            self.ir_branch = GatedMobileNetPyramid('ir', **(auxiliary_cfg or {}))
            self.depth_branch = GatedMobileNetPyramid('depth', **(auxiliary_cfg or {}))
        else:
            raise ValueError(f'unknown auxiliary_kind: {auxiliary_kind}')
        self.ir_limit, self.depth_limit = ir_limit, depth_limit
        self.enabled = (True, True)
        self.modality_dropout = 0.
        self.last_ratios = {}
        self.last_fused_ratios = None
        self.stage = 'ir'
        self.train(False)

    def init_weights(self):
        super().init_weights()
        self.ir_branch.reset_projections()
        self.depth_branch.reset_projections()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.neck.eval()
        # Detection heads need training mode for denoising queries, but their
        # normalization buffers and dropout must remain frozen/deterministic.
        for name, module in self.named_modules():
            if not name.startswith(('ir_branch', 'depth_branch')) and isinstance(module, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout)):
                module.eval()
        if hasattr(self, 'ir_branch'):
            self.ir_branch.train(mode and self.stage in ('ir', 'joint'))
            self.depth_branch.train(mode and self.stage in ('depth', 'joint'))
        return self

    def set_stage(self, stage):
        if stage not in ('ir', 'depth', 'joint'):
            raise ValueError(stage)
        self.stage = stage
        for name in ('ir', 'depth'):
            branch = getattr(self, name + '_branch')
            active = stage in (name, 'joint')
            if hasattr(branch, 'set_trainable'):
                branch.set_trainable(active)
            else:
                branch.requires_grad_(active)
        self.enabled = (True, stage != 'ir')
        self.modality_dropout = .1 if stage == 'joint' else 0.
        self.train(self.training)

    def extract_feat(self, img, img_metas=None):
        if img.shape[1] != 6:
            raise ValueError('expected RGB (3), IR (1), depth+mask (2) packed channels')
        with torch.no_grad():
            rgb = super().extract_feat(img[:, :3], img_metas)
        fused = [x.float() for x in rgb]
        self.last_ratios = {}
        for name, branch, value, limit, enabled in (
            ('ir', self.ir_branch, img[:, 3:4], self.ir_limit, self.enabled[0]),
            ('depth', self.depth_branch, img[:, 4:6], self.depth_limit, self.enabled[1])):
            if not enabled or limit == 0:
                self.last_ratios[name] = torch.zeros(img.shape[0], 5, device=img.device)
                continue
            if self.auxiliary_kind in ('mobilenet_v3_small', 'gated_mobilenet_v3_small'):
                residuals, ratios = branch(value, rgb, limit, img_metas=img_metas)
            else:
                residuals, ratios = branch(value, rgb, limit)
            if self.training and self.modality_dropout:
                keep = (torch.rand(img.shape[0], 1, 1, 1, device=img.device) >= self.modality_dropout).float()
                residuals = [r * keep for r in residuals]
                ratios = ratios * keep.flatten()[:, None]
            fused = [x + r for x, r in zip(fused, residuals)]
            self.last_ratios[name] = ratios.detach()
        output = tuple(x.to(reference.dtype) for x, reference in zip(fused, rgb))
        if self.auxiliary_kind in ('mobilenet_v3_small', 'gated_mobilenet_v3_small'):
            with torch.no_grad():
                self.last_fused_ratios = torch.stack([
                    (current.float() - reference.float()).square().mean((1, 2, 3)).sqrt()
                    / reference.float().square().mean((1, 2, 3)).sqrt().clamp_min(1e-12)
                    for current, reference in zip(output, rgb)], dim=1)
        return output


def strict_load(model, checkpoint, allow_aux_missing=False):
    payload = torch.load(str(checkpoint), map_location='cpu')
    source = payload.get('state_dict', payload)
    source = {k.removeprefix('module.'): v for k, v in source.items()}
    target = model.state_dict()
    missing = set(target) - set(source)
    unexpected = set(source) - set(target)
    allowed = {k for k in missing if k.startswith(('ir_branch.', 'depth_branch.'))} if allow_aux_missing else set()
    mismatched = [k for k in source.keys() & target.keys() if source[k].shape != target[k].shape]
    if missing - allowed or unexpected or mismatched:
        raise RuntimeError(f'checkpoint mismatch: missing={sorted(missing-allowed)}, unexpected={sorted(unexpected)}, shapes={mismatched}')
    # BatchNorm's loader synthesizes a zero num_batches_tracked when an entire
    # missing branch has no checkpoint metadata. Preserve already pretrained
    # auxiliary state explicitly rather than letting that fallback reset it.
    if allow_aux_missing:
        source.update({k: target[k] for k in allowed})
    model.load_state_dict(source, strict=True)
    return payload


def original_digest(model):
    import hashlib
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if not name.startswith(('ir_branch.', 'depth_branch.')):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def module_digest(module):
    import hashlib
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
