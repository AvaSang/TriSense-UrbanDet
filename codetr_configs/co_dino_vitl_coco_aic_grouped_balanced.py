_base_ = [
    '../third_party/Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco.py'
]

classes = (
    'person', 'boat', 'animal', 'seat', 'sign', 'bicycle',
    'car', 'ball', 'light', 'garbage_can', 'uav', 'tricycle',
)
annotation_root = 'data/annotations'
num_dec_layer = 6
lambda_2 = 2.0

# The official 1536 maximum produces a 7.91 GiB recomputation allocation on
# the 24 GiB campaign cards.  Controlled 1408 and 1280 probes also exceeded
# the card after gradient buffers had accumulated.  Keep the official
# 32-pixel scale ladder and all model heads, but stop at 1024; inference
# remains at 2048x1280
# scale inherited from the base config.
train_scales = [(size, 2400) for size in range(480, 1025, 32)]
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(
        type='AutoAugment',
        policies=[
            [
                dict(
                    type='Resize', img_scale=train_scales,
                    multiscale_mode='value', keep_ratio=True)
            ],
            [
                dict(
                    type='Resize',
                    img_scale=[(400, 4200), (500, 4200), (600, 4200)],
                    multiscale_mode='value', keep_ratio=True),
                dict(
                    type='RandomCrop', crop_type='absolute_range',
                    crop_size=(384, 600), allow_negative_crop=True),
                dict(
                    type='Resize', img_scale=train_scales,
                    multiscale_mode='value', override=True, keep_ratio=True)
            ]
        ]),
    dict(
        type='Normalize', mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375], to_rgb=True),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels'])
]

# MMCV treats the auxiliary-head lists atomically, so preserve their official
# ViT-L definitions while replacing only class-dependent output dimensions.
model = dict(
    query_head=dict(num_classes=12),
    roi_head=[
        dict(
            type='CoStandardRoIHead',
            bbox_roi_extractor=dict(
                type='SingleRoIExtractor',
                roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
                out_channels=256,
                featmap_strides=[4, 8, 16, 32, 64],
                finest_scale=56),
            bbox_head=dict(
                type='ConvFCBBoxHead',
                num_shared_convs=4,
                num_shared_fcs=1,
                in_channels=256,
                conv_out_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=12,
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0.0, 0.0, 0.0, 0.0],
                    target_stds=[0.05, 0.05, 0.1, 0.1]),
                reg_class_agnostic=True,
                reg_decoded_bbox=True,
                norm_cfg=dict(type='GN', num_groups=32),
                loss_cls=dict(
                    type='CrossEntropyLoss', use_sigmoid=False,
                    loss_weight=1.0 * num_dec_layer * lambda_2),
                loss_bbox=dict(
                    type='GIoULoss',
                    loss_weight=10.0 * num_dec_layer * lambda_2)))
    ],
    bbox_head=[
        dict(
            type='CoATSSHead',
            num_classes=12,
            in_channels=256,
            stacked_convs=1,
            feat_channels=256,
            anchor_generator=dict(
                type='AnchorGenerator',
                ratios=[1.0],
                octave_base_scale=8,
                scales_per_octave=1,
                strides=[4, 8, 16, 32, 64, 128]),
            bbox_coder=dict(
                type='DeltaXYWHBBoxCoder',
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[0.1, 0.1, 0.2, 0.2]),
            loss_cls=dict(
                type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25,
                loss_weight=1.0 * num_dec_layer * lambda_2),
            loss_bbox=dict(
                type='GIoULoss', loss_weight=2.0 * num_dec_layer * lambda_2),
            loss_centerness=dict(
                type='CrossEntropyLoss', use_sigmoid=True,
                loss_weight=1.0 * num_dec_layer * lambda_2))
    ])

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    train=dict(
        ann_file=f'{annotation_root}/train_balanced.json',
        img_prefix='',
        classes=classes,
        filter_empty_gt=False,
        pipeline=train_pipeline),
    val=dict(
        ann_file=f'{annotation_root}/val.json',
        img_prefix='',
        classes=classes),
    test=dict(
        ann_file=f'{annotation_root}/val.json',
        img_prefix='',
        classes=classes))

load_from = (
    'weight/codetr/'
    'co_dino_5scale_vit_large_coco_aic12.pth'
)
resume_from = None

optimizer = dict(
    type='AdamW',
    lr=5e-5,
    weight_decay=0.01,
    constructor='LayerDecayOptimizerConstructor',
    paramwise_cfg=dict(num_layers=24, layer_decay_rate=0.8))
fp16 = None
optimizer_config = dict(
    type='GradientCumulativeFp16OptimizerHook',
    cumulative_iters=16,
    loss_scale=dict(
        init_scale=16.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2000),
    grad_clip=dict(max_norm=0.1, norm_type=2))
# The official checkpoint already includes the high-quality detector weights.
# Avoid a second full model copy from the upstream EMA hook on a 24 GB card.
custom_hooks = []
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=1000,
    warmup_ratio=0.01,
    step=[64, 72])
runner = dict(type='EpochBasedRunner', max_epochs=80)
evaluation = dict(
    interval=1,
    metric='bbox',
    classwise=True,
    save_best='bbox_mAP',
    rule='greater')
checkpoint_config = dict(interval=5, max_keep_ckpts=-1)
log_config = dict(interval=20, hooks=[dict(type='TextLoggerHook')])

seed = 20261620
deterministic = False
auto_resume = True
work_dir = (
    'runs/'
    'co_dino_vitl_coco_aic_grouped_balanced_e80_seed20261620'
)
