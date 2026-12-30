cudnn_benchmark = False
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=1000,
        max_keep_ckpts=2,
        rule='greater',
        save_best='mIoU',
        type='CheckpointHook'),
    logger=dict(interval=50, log_metric_by_epoch=False, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='SegVisualizationHook'))
default_scope = 'mmseg'
device = 'cuda'
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
experiment = dict(
    batch_size=2,
    crop_size=256,
    initialization='ImageNet backbone; task heads initialized afresh',
    max_iters=40000,
    model='vssd',
    protocol='deduplicated',
    seed=42)
gpu_ids = [
    0,
]
launcher = 'none'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=False)
model = dict(
    auxiliary_head=dict(
        act_cfg=dict(inplace=False, type='ReLU'),
        align_corners=False,
        channels=256,
        concat_input=False,
        dropout_ratio=0.1,
        ignore_index=255,
        in_channels=384,
        in_index=2,
        loss_decode=dict(
            loss_weight=0.4, type='CrossEntropyLoss', use_sigmoid=False),
        norm_cfg=dict(requires_grad=True, type='BN'),
        num_classes=6,
        num_convs=1,
        type='FCNHead'),
    backbone=dict(
        async_state=[
            12,
            24,
            48,
            64,
        ],
        attn_types=[
            'mamba2',
            'mamba2',
            'mamba2',
            'standard',
        ],
        bidirection=False,
        depths=(
            2,
            2,
            8,
            2,
        ),
        drop_path_rate=0.2,
        embed_dim=96,
        exp_da=True,
        linear_attn_duality=True,
        mlp_ratio=3.0,
        num_heads=(
            4,
            4,
            8,
            16,
        ),
        out_indices=(
            0,
            1,
            2,
            3,
        ),
        pretrained=None,
        rmt_downsample=True,
        rmt_patch_embed=True,
        rope=True,
        simple_downsample=False,
        simple_patch_embed=False,
        ssd_chunk_size=256,
        ssd_expansion=1,
        ssd_linear_norm=True,
        ssd_positve_dA=True,
        type='MM_VSSD',
        use_cpe=True),
    data_preprocessor=dict(
        bgr_to_rgb=True,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        pad_val=0,
        seg_pad_val=255,
        size=(
            256,
            256,
        ),
        std=[
            58.395,
            57.12,
            57.375,
        ],
        test_cfg=dict(size_divisor=32),
        type='SegDataPreProcessor'),
    decode_head=dict(
        act_cfg=dict(inplace=False, type='ReLU'),
        align_corners=False,
        channels=512,
        dropout_ratio=0.1,
        ignore_index=255,
        in_channels=[
            96,
            192,
            384,
            768,
        ],
        in_index=[
            0,
            1,
            2,
            3,
        ],
        loss_decode=dict(
            loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=False),
        norm_cfg=dict(requires_grad=True, type='BN'),
        num_classes=6,
        pool_scales=(
            1,
            2,
            3,
            6,
        ),
        type='UPerHead'),
    pretrained=None,
    test_cfg=dict(crop_size=(
        256,
        256,
    ), mode='slide', stride=(
        128,
        128,
    )),
    train_cfg=dict(),
    type='EncoderDecoder')
optim_wrapper = dict(
    clip_grad=dict(max_norm=1.0, norm_type=2),
    optimizer=dict(
        betas=(
            0.9,
            0.999,
        ), lr=6e-05, type='AdamW', weight_decay=0.01),
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0, by_epoch=False, end=500, start_factor=0.001, type='LinearLR'),
    dict(
        begin=500,
        by_epoch=False,
        end=40000,
        eta_min=0.0,
        power=1.0,
        type='PolyLR'),
]
randomness = dict(deterministic=False, seed=42)
resume = False
seed = 42
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='splits/deduplicated/test.txt',
        data_prefix=dict(img_path='img_dir/test', seg_map_path='ann_dir/test'),
        data_root='data/cugmine',
        ignore_index=255,
        img_suffix='.tif',
        metainfo=dict(
            classes=(
                'grass',
                'forest',
                'building',
                'road',
                'bareland',
                'water',
            ),
            palette=[
                [
                    128,
                    255,
                    0,
                ],
                [
                    0,
                    128,
                    0,
                ],
                [
                    255,
                    0,
                    0,
                ],
                [
                    255,
                    255,
                    0,
                ],
                [
                    128,
                    64,
                    0,
                ],
                [
                    0,
                    0,
                    255,
                ],
            ]),
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(reduce_zero_label=False, type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
        reduce_zero_label=False,
        seg_map_suffix='.tif',
        test_mode=True,
        type='BaseSegDataset'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mDice',
        'mFscore',
    ], type='IoUMetric')
train_cfg = dict(max_iters=40000, type='IterBasedTrainLoop', val_interval=1000)
train_dataloader = dict(
    batch_size=2,
    dataset=dict(
        ann_file='splits/deduplicated/train.txt',
        data_prefix=dict(
            img_path='img_dir/train', seg_map_path='ann_dir/train'),
        data_root='data/cugmine',
        ignore_index=255,
        img_suffix='.tif',
        metainfo=dict(
            classes=(
                'grass',
                'forest',
                'building',
                'road',
                'bareland',
                'water',
            ),
            palette=[
                [
                    128,
                    255,
                    0,
                ],
                [
                    0,
                    128,
                    0,
                ],
                [
                    255,
                    0,
                    0,
                ],
                [
                    255,
                    255,
                    0,
                ],
                [
                    128,
                    64,
                    0,
                ],
                [
                    0,
                    0,
                    255,
                ],
            ]),
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(reduce_zero_label=False, type='LoadAnnotations'),
            dict(
                cat_max_ratio=0.95, crop_size=(
                    256,
                    256,
                ), type='RandomCrop'),
            dict(prob=0.5, type='RandomFlip'),
            dict(type='PhotoMetricDistortion'),
            dict(type='PackSegInputs'),
        ],
        reduce_zero_label=False,
        seg_map_suffix='.tif',
        test_mode=False,
        type='BaseSegDataset'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='InfiniteSampler'))
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='splits/deduplicated/val.txt',
        data_prefix=dict(img_path='img_dir/val', seg_map_path='ann_dir/val'),
        data_root='data/cugmine',
        ignore_index=255,
        img_suffix='.tif',
        metainfo=dict(
            classes=(
                'grass',
                'forest',
                'building',
                'road',
                'bareland',
                'water',
            ),
            palette=[
                [
                    128,
                    255,
                    0,
                ],
                [
                    0,
                    128,
                    0,
                ],
                [
                    255,
                    0,
                    0,
                ],
                [
                    255,
                    255,
                    0,
                ],
                [
                    128,
                    64,
                    0,
                ],
                [
                    0,
                    0,
                    255,
                ],
            ]),
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(reduce_zero_label=False, type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ],
        reduce_zero_label=False,
        seg_map_suffix='.tif',
        test_mode=True,
        type='BaseSegDataset'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mDice',
        'mFscore',
    ], type='IoUMetric')
visualizer = dict(
    type='SegLocalVisualizer', vis_backends=[
        dict(type='LocalVisBackend'),
    ])
work_dir = 'work_dirs/vssd_deduplicated'
