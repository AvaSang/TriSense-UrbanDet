import runtime as _rt
"""Scheme A, prepared for a future short experiment; no training performed."""
_base_ = 'quick_cnn_train.py'

model = dict(
    auxiliary_kind='mobilenet_v3_small',
    auxiliary_cfg=dict(
        checkpoint=str(_rt.MOBILENET_WEIGHTS),
        input_scale=.5,
        ir_mean=.44399784953621363,
        ir_std=.2359872017434608),
    ir_limit=.001,
    depth_limit=.0005)

meta_keys = ('filename', 'ori_filename', 'ori_shape', 'img_shape', 'pad_shape',
             'scale_factor', 'flip', 'flip_direction', 'img_norm_cfg', 'depth_encoding')
train_pipeline = [
    dict(type='LoadAlignedModalities', mask_aware_depth=True,
         statistics=str(_rt.DATA / 'statistics.json')),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', flip_ratio=.5),
    dict(type='AutoAugment', policies=[
        [dict(type='SharedResize', mask_aware_depth=True,
              img_scale=[(480, 2400), (512, 2400)], multiscale_mode='value', keep_ratio=True)],
        [dict(type='SharedResize', mask_aware_depth=True,
              img_scale=[(400, 4200), (500, 4200), (600, 4200)], multiscale_mode='value', keep_ratio=True),
         dict(type='SharedRandomCrop', crop_type='absolute_range', crop_size=(384, 600),
              allow_negative_crop=True),
         dict(type='SharedResize', mask_aware_depth=True,
              img_scale=[(480, 2400), (512, 2400)], multiscale_mode='value',
              override=True, keep_ratio=True)]]),
    dict(type='NormalizeRGBOnly', mean=[123.675, 116.28, 103.53],
         std=[58.395, 57.12, 57.375], to_rgb=True),
    dict(type='Pad', size_divisor=32, pad_val=dict(img=0, masks=0, seg=0)),
    dict(type='PackAlignedModalities'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels'], meta_keys=meta_keys)]

test_pipeline = [
    dict(type='LoadAlignedModalities', mask_aware_depth=True,
         statistics=str(_rt.DATA / 'statistics.json')),
    dict(type='MultiScaleFlipAug', img_scale=(2048, 1280), flip=False, transforms=[
        dict(type='SharedResize', mask_aware_depth=True, keep_ratio=True),
        dict(type='RandomFlip'),
        dict(type='NormalizeRGBOnly', mean=[123.675, 116.28, 103.53],
             std=[58.395, 57.12, 57.375], to_rgb=True),
        dict(type='Pad', size_divisor=32, pad_val=dict(img=0, masks=0, seg=0)),
        dict(type='PackAlignedModalities'),
        dict(type='Collect', keys=['img'], meta_keys=meta_keys)])]

data = dict(train=dict(pipeline=train_pipeline), val=dict(pipeline=test_pipeline),
            test=dict(pipeline=test_pipeline))
load_from = str(_rt.WEIGHTS_ROOT / 'rgb_epoch15' / 'epoch_15.pth')
work_dir = str(_rt.RUNS / 'scheme_a')
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=.01)
optimizer_config = dict(cumulative_iters=4)
experiment = dict(
    mode='scheme_a_prepared_untrained', auxiliary_pretrained=True,
    auxiliary_pretraining_modalities=['RGB'], auxiliary_pretraining_dataset='ImageNet-1K',
    auxiliary_encoder_frozen=True, projections_zero_initialized=True,
    accumulation=4, dropout=0., stages=[],
    optimizer_updates=0, micro_batches=0, full_epochs_planned=0,
    proposed_training_seconds=600, proposed_max_updates=300,
    training_ir_limit=.001, training_depth_limit=.0005,
    inference_ir_limit=.0001, inference_depth_limit=.00005,
    full_map_evaluation_performed=False)
