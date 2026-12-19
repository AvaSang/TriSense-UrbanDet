import runtime as _rt
dataset_type = 'CocoDataset'
data_root = 'data/coco/'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(
        type='LoadAlignedModalities',
        mask_aware_depth=True,
        statistics=
        str(_rt.DATA / 'statistics.json')
    ),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(
        type='AutoAugment',
        policies=[[{
            'type': 'SharedResize',
            'mask_aware_depth': True,
            'img_scale': [(480, 2400), (512, 2400)],
            'multiscale_mode': 'value',
            'keep_ratio': True
        }],
                  [{
                      'type': 'SharedResize',
                      'mask_aware_depth': True,
                      'img_scale': [(400, 4200), (500, 4200), (600, 4200)],
                      'multiscale_mode': 'value',
                      'keep_ratio': True
                  }, {
                      'type': 'SharedRandomCrop',
                      'crop_type': 'absolute_range',
                      'crop_size': (384, 600),
                      'allow_negative_crop': True
                  }, {
                      'type': 'SharedResize',
                      'mask_aware_depth': True,
                      'img_scale': [(480, 2400), (512, 2400)],
                      'multiscale_mode': 'value',
                      'override': True,
                      'keep_ratio': True
                  }]]),
    dict(
        type='NormalizeRGBOnly',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='Pad', size_divisor=32, pad_val=dict(img=0, masks=0, seg=0)),
    dict(type='PackAlignedModalities'),
    dict(
        type='Collect',
        keys=['img', 'gt_bboxes', 'gt_labels'],
        meta_keys=('filename', 'ori_filename', 'ori_shape', 'img_shape',
                   'pad_shape', 'scale_factor', 'flip', 'flip_direction',
                   'img_norm_cfg', 'depth_encoding'))
]
test_pipeline = [
    dict(
        type='LoadAlignedModalities',
        mask_aware_depth=True,
        statistics=
        str(_rt.DATA / 'statistics.json')
    ),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(2048, 1280),
        flip=False,
        transforms=[
            dict(type='SharedResize', mask_aware_depth=True, keep_ratio=True),
            dict(type='RandomFlip'),
            dict(
                type='NormalizeRGBOnly',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='Pad',
                size_divisor=32,
                pad_val=dict(img=0, masks=0, seg=0)),
            dict(type='PackAlignedModalities'),
            dict(
                type='Collect',
                keys=['img'],
                meta_keys=('filename', 'ori_filename', 'ori_shape',
                           'img_shape', 'pad_shape', 'scale_factor', 'flip',
                           'flip_direction', 'img_norm_cfg', 'depth_encoding'))
        ])
]
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    train=dict(
        type='CocoDataset',
        ann_file=
        str(_rt.DATA / 'train_balanced.json'),
        img_prefix='',
        pipeline=[
            dict(
                type='LoadAlignedModalities',
                mask_aware_depth=True,
                statistics=
                str(_rt.DATA / 'statistics.json')
            ),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(type='RandomFlip', flip_ratio=0.5),
            dict(
                type='AutoAugment',
                policies=[[{
                    'type': 'SharedResize',
                    'mask_aware_depth': True,
                    'img_scale': [(480, 2400), (512, 2400)],
                    'multiscale_mode': 'value',
                    'keep_ratio': True
                }],
                          [{
                              'type': 'SharedResize',
                              'mask_aware_depth': True,
                              'img_scale': [(400, 4200), (500, 4200),
                                            (600, 4200)],
                              'multiscale_mode': 'value',
                              'keep_ratio': True
                          }, {
                              'type': 'SharedRandomCrop',
                              'crop_type': 'absolute_range',
                              'crop_size': (384, 600),
                              'allow_negative_crop': True
                          }, {
                              'type': 'SharedResize',
                              'mask_aware_depth': True,
                              'img_scale': [(480, 2400), (512, 2400)],
                              'multiscale_mode': 'value',
                              'override': True,
                              'keep_ratio': True
                          }]]),
            dict(
                type='NormalizeRGBOnly',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='Pad',
                size_divisor=32,
                pad_val=dict(img=0, masks=0, seg=0)),
            dict(type='PackAlignedModalities'),
            dict(
                type='Collect',
                keys=['img', 'gt_bboxes', 'gt_labels'],
                meta_keys=('filename', 'ori_filename', 'ori_shape',
                           'img_shape', 'pad_shape', 'scale_factor', 'flip',
                           'flip_direction', 'img_norm_cfg', 'depth_encoding'))
        ],
        filter_empty_gt=False,
        classes=('person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car',
                 'ball', 'light', 'garbage_can', 'uav', 'tricycle')),
    val=dict(
        type='CocoDataset',
        ann_file=
        str(_rt.DATA / 'val.json'),
        img_prefix='',
        pipeline=[
            dict(
                type='LoadAlignedModalities',
                mask_aware_depth=True,
                statistics=
                str(_rt.DATA / 'statistics.json')
            ),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(2048, 1280),
                flip=False,
                transforms=[
                    dict(
                        type='SharedResize',
                        mask_aware_depth=True,
                        keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='NormalizeRGBOnly',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(
                        type='Pad',
                        size_divisor=32,
                        pad_val=dict(img=0, masks=0, seg=0)),
                    dict(type='PackAlignedModalities'),
                    dict(
                        type='Collect',
                        keys=['img'],
                        meta_keys=('filename', 'ori_filename', 'ori_shape',
                                   'img_shape', 'pad_shape', 'scale_factor',
                                   'flip', 'flip_direction', 'img_norm_cfg',
                                   'depth_encoding'))
                ])
        ],
        classes=('person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car',
                 'ball', 'light', 'garbage_can', 'uav', 'tricycle')),
    test=dict(
        type='CocoDataset',
        ann_file=
        str(_rt.DATA / 'val.json'),
        img_prefix='',
        pipeline=[
            dict(
                type='LoadAlignedModalities',
                mask_aware_depth=True,
                statistics=
                str(_rt.DATA / 'statistics.json')
            ),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(2048, 1280),
                flip=False,
                transforms=[
                    dict(
                        type='SharedResize',
                        mask_aware_depth=True,
                        keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='NormalizeRGBOnly',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(
                        type='Pad',
                        size_divisor=32,
                        pad_val=dict(img=0, masks=0, seg=0)),
                    dict(type='PackAlignedModalities'),
                    dict(
                        type='Collect',
                        keys=['img'],
                        meta_keys=('filename', 'ori_filename', 'ori_shape',
                                   'img_shape', 'pad_shape', 'scale_factor',
                                   'flip', 'flip_direction', 'img_norm_cfg',
                                   'depth_encoding'))
                ])
        ],
        classes=('person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car',
                 'ball', 'light', 'garbage_can', 'uav', 'tricycle')))
evaluation = dict(
    interval=1,
    metric='bbox',
    classwise=True,
    save_best='bbox_mAP',
    rule='greater')
checkpoint_config = dict(interval=5, max_keep_ckpts=-1)
log_config = dict(interval=20, hooks=[dict(type='TextLoggerHook')])
custom_hooks = []
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = str(_rt.SCHEME_WEIGHTS)
resume_from = None
workflow = [('train', 1)]
opencv_num_threads = 0
mp_start_method = 'fork'
auto_scale_lr = dict(enable=False, base_batch_size=16)
pretrained = None
window_block_indexes = [
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26
]
residual_block_indexes = []
num_dec_layer = 6
lambda_2 = 2.0
model = dict(
    type='ResidualCoDINO',
    backbone=dict(
        type='ViT',
        img_size=1536,
        pretrain_img_size=512,
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=2.6666666666666665,
        drop_path_rate=0.4,
        window_size=24,
        window_block_indexes=[
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24,
            25, 26
        ],
        residual_block_indexes=[],
        qkv_bias=True,
        use_act_checkpoint=True,
        init_cfg=None),
    neck=dict(
        type='SFP',
        in_channels=[1024],
        out_channels=256,
        num_outs=5,
        use_p2=True,
        use_act_checkpoint=False),
    rpn_head=dict(
        type='RPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            octave_base_scale=4,
            scales_per_octave=3,
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64, 128]),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[1.0, 1.0, 1.0, 1.0]),
        loss_cls=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=12.0),
        loss_bbox=dict(type='L1Loss', loss_weight=12.0)),
    query_head=dict(
        type='CoDINOHead',
        num_query=1500,
        num_classes=12,
        num_feature_levels=5,
        in_channels=2048,
        sync_cls_avg_factor=True,
        as_two_stage=True,
        with_box_refine=True,
        mixed_selection=True,
        dn_cfg=dict(
            type='CdnQueryGenerator',
            noise_scale=dict(label=0.5, box=0.4),
            group_cfg=dict(dynamic=True, num_groups=None, num_dn_queries=300)),
        transformer=dict(
            type='CoDinoTransformer',
            with_pos_coord=True,
            with_coord_feat=False,
            num_co_heads=2,
            num_feature_levels=5,
            encoder=dict(
                type='DetrTransformerEncoder',
                num_layers=6,
                with_cp=6,
                transformerlayers=dict(
                    type='BaseTransformerLayer',
                    attn_cfgs=dict(
                        type='MultiScaleDeformableAttention',
                        embed_dims=256,
                        num_levels=5,
                        dropout=0.0),
                    feedforward_channels=2048,
                    ffn_dropout=0.0,
                    operation_order=('self_attn', 'norm', 'ffn', 'norm'))),
            decoder=dict(
                type='DinoTransformerDecoder',
                num_layers=6,
                return_intermediate=True,
                transformerlayers=dict(
                    type='DetrTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.0),
                        dict(
                            type='MultiScaleDeformableAttention',
                            embed_dims=256,
                            num_levels=5,
                            dropout=0.0)
                    ],
                    feedforward_channels=2048,
                    ffn_dropout=0.0,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')))),
        positional_encoding=dict(
            type='SinePositionalEncoding',
            num_feats=128,
            temperature=20,
            normalize=True),
        loss_cls=dict(
            type='QualityFocalLoss',
            use_sigmoid=True,
            beta=2.0,
            loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0)),
    roi_head=[
        dict(
            type='CoStandardRoIHead',
            bbox_roi_extractor=dict(
                type='SingleRoIExtractor',
                roi_layer=dict(
                    type='RoIAlign', output_size=7, sampling_ratio=0),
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
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    loss_weight=12.0),
                loss_bbox=dict(type='GIoULoss', loss_weight=120.0)))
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
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=12.0),
            loss_bbox=dict(type='GIoULoss', loss_weight=24.0),
            loss_centerness=dict(
                type='CrossEntropyLoss', use_sigmoid=True, loss_weight=12.0))
    ],
    train_cfg=[
        dict(
            assigner=dict(
                type='HungarianAssigner',
                cls_cost=dict(type='FocalLossCost', weight=2.0),
                reg_cost=dict(
                    type='BBoxL1Cost', weight=5.0, box_format='xywh'),
                iou_cost=dict(type='IoUCost', iou_mode='giou', weight=2.0))),
        dict(
            rpn=dict(
                assigner=dict(
                    type='MaxIoUAssigner',
                    pos_iou_thr=0.7,
                    neg_iou_thr=0.3,
                    min_pos_iou=0.3,
                    match_low_quality=True,
                    ignore_iof_thr=-1),
                sampler=dict(
                    type='RandomSampler',
                    num=256,
                    pos_fraction=0.5,
                    neg_pos_ub=-1,
                    add_gt_as_proposals=False),
                allowed_border=-1,
                pos_weight=-1,
                debug=False),
            rpn_proposal=dict(
                nms_pre=4000,
                max_per_img=1000,
                nms=dict(type='nms', iou_threshold=0.7),
                min_bbox_size=0),
            rcnn=dict(
                assigner=dict(
                    type='MaxIoUAssigner',
                    pos_iou_thr=0.5,
                    neg_iou_thr=0.5,
                    min_pos_iou=0.5,
                    match_low_quality=False,
                    ignore_iof_thr=-1),
                sampler=dict(
                    type='RandomSampler',
                    num=512,
                    pos_fraction=0.25,
                    neg_pos_ub=-1,
                    add_gt_as_proposals=True),
                pos_weight=-1,
                debug=False)),
        dict(
            assigner=dict(type='ATSSAssigner', topk=9),
            allowed_border=-1,
            pos_weight=-1,
            debug=False)
    ],
    test_cfg=[
        dict(max_per_img=1000, nms=dict(type='soft_nms', iou_threshold=0.8)),
        dict(
            rpn=dict(
                nms_pre=8000,
                max_per_img=2000,
                nms=dict(type='nms', iou_threshold=0.9),
                min_bbox_size=0),
            rcnn=dict(
                score_thr=0.0,
                mask_thr_binary=0.5,
                nms=dict(type='soft_nms', iou_threshold=0.5),
                max_per_img=1000)),
        dict(
            nms_pre=1000,
            min_bbox_size=0,
            score_thr=0.0,
            nms=dict(type='soft_nms', iou_threshold=0.6),
            max_per_img=100)
    ],
    ir_limit=0.0001,
    depth_limit=5e-05,
    auxiliary_kind='mobilenet_v3_small',
    auxiliary_cfg=dict(
        checkpoint=
        str(_rt.MOBILENET_WEIGHTS),
        input_scale=0.5,
        ir_mean=0.44399784953621363,
        ir_std=0.2359872017434608))
lr_config = None
runner = dict(type='EpochBasedRunner', max_epochs=12)
optimizer_config = dict(
    grad_clip=dict(max_norm=0.1, norm_type=2),
    type='GradientCumulativeFp16OptimizerHook',
    cumulative_iters=4,
    loss_scale=dict(
        init_scale=16.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2000))
optimizer = dict(type='AdamW', lr=0.0001, weight_decay=0.01)
classes = ('person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car',
           'ball', 'light', 'garbage_can', 'uav', 'tricycle')
annotation_root = str(_rt.DATA)
train_scales = [(480, 2400), (512, 2400), (544, 2400), (576, 2400), (608,
                                                                     2400),
                (640, 2400), (672, 2400), (704, 2400), (736, 2400), (768,
                                                                     2400),
                (800, 2400), (832, 2400), (864, 2400), (896, 2400),
                (928, 2400), (960, 2400), (992, 2400), (1024, 2400)]
fp16 = None
seed = 20261620
deterministic = False
auto_resume = False
work_dir = str(_rt.RUNS / 'scheme_a')
custom_imports = dict(imports=['multimodal'], allow_failed_imports=False)
experiment = dict(
    stages=[],
    accumulation=4,
    grad_clip=0.1,
    dropout=0.0,
    seed=20261005,
    rgb_checkpoint_training_unique_images=2000,
    auxiliary_training_unique_images=1600,
    auxiliary_balanced_entries=2623,
    evaluation_unique_images=400,
    evaluation_role=
    'diagnostic: RGB checkpoint was trained on these images; auxiliary branches were not',
    independent_heldout_validation=False,
    mode='scheme_a_trained_candidate_unscored',
    auxiliary_pretrained=True,
    auxiliary_pretraining_modalities=['RGB'],
    auxiliary_pretraining_dataset='ImageNet-1K',
    auxiliary_encoder_frozen=True,
    projections_zero_initialized=True,
    optimizer_updates=195,
    micro_batches=780,
    full_epochs_planned=0,
    proposed_training_seconds=600,
    proposed_max_updates=300,
    training_ir_limit=0.001,
    training_depth_limit=0.0005,
    inference_ir_limit=0.0001,
    inference_depth_limit=5e-05,
    full_map_evaluation_performed=False)
meta_keys = ('filename', 'ori_filename', 'ori_shape', 'img_shape', 'pad_shape',
             'scale_factor', 'flip', 'flip_direction', 'img_norm_cfg',
             'depth_encoding')
