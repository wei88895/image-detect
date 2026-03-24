_base_ = ['./rotated-retinanet-rbox-le90_r50_fpn_rr-6x_hrsc.py']

model = dict(
    type='RotatedRetinaNetSelfDistillRE',
    probe_enabled=True,
    c3_index=1,
    probe_sup_weight=1.0,
    bbox_head=dict(type='RotatedRetinaHead'),
    probe_neck=dict(
        type='C3ProbeNeck',
        in_channels=512,
        out_channels=256,
        num_outs=5,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU')),
    probe_head=dict(
        type='RotatedRetinaHead',
        num_classes=1,
        in_channels=256,
        stacked_convs=4,
        feat_channels=256,
        anchor_generator=dict(
            type='FakeRotatedAnchorGenerator',
            angle_version='le90',
            octave_base_scale=4,
            scales_per_octave=3,
            ratios=[1.0, 0.5, 2.0],
            strides=[8, 16, 32, 64, 128]),
        bbox_coder=dict(
            type='DeltaXYWHTRBBoxCoder',
            angle_version='le90',
            norm_factor=None,
            edge_swap=True,
            proj_xy=True,
            target_means=(.0, .0, .0, .0, .0),
            target_stds=(1.0, 1.0, 1.0, 1.0, 1.0)),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='mmdet.L1Loss', loss_weight=1.0)),
    distill_cfg=dict(
        temperature=2.0,
        gamma_cls=1.0,
        gamma_reg=1.0,
        gamma_angle=0.5,
        gamma_feat=0.25,
        reg_conf_thr=0.05,
        beta=1.0,
        feat_level=0),
    ratio_cfg=dict(ema_m=0.1, tau=1.0, margin=0.0, rho=0.1, eps=1e-6),
    re_consistency_cfg=dict(
        enabled=True,
        conf_thr=0.4,
        topM=50,
        kappa=1.0,
        eta=1.0,
        use_sym=False,
        min_bbox_size=2.0),
    early_exit_cfg=dict(enabled=False),
    test_cfg=dict(use_probe=False))

train_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args={{_base_.backend_args}}),
    dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
    dict(type='mmdet.Resize', scale=(800, 512), keep_ratio=True),
    dict(
        type='mmdet.RandomFlip',
        prob=0.75,
        direction=['horizontal', 'vertical', 'diagonal']),
    dict(
        type='DualViewKeepShapeRotate',
        prob=1.0,
        angle_range=180,
        angle_version='le90',
        min_bbox_size=2.0),
    dict(type='PackDualViewDetInputs')
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
