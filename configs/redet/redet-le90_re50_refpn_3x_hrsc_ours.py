import copy

_base_ = ['./redet-le90_re50_refpn_3x_hrsc.py']


def _load_redet_base():
    from mmengine.config import Config
    base_cfg = Config.fromfile('configs/redet/redet-le90_re50_refpn_3x_hrsc.py')
    return copy.deepcopy(base_cfg.model), base_cfg.get('backend_args', None)


teacher_detector_template, base_backend_args = _load_redet_base()
del _load_redet_base

probe_source = 'neck_p3'
probe_detach_backbone = True
kd_start_epoch = 5
kd_warmup_epochs = 5
re_start_epoch = 10
re_warmup_epochs = 5
ratio_gaussian_mu = 0.0
ratio_gaussian_sigma = 1.0
keep_shape_angle_range = 180
keep_shape_min_bbox_size = 2.0

probe_train_cfg = dict(
    assigner=dict(
        type='mmdet.MaxIoUAssigner',
        pos_iou_thr=0.5,
        neg_iou_thr=0.4,
        min_pos_iou=0,
        ignore_iof_thr=-1,
        iou_calculator=dict(type='RBboxOverlaps2D')),
    sampler=dict(type='mmdet.PseudoSampler'),
    allowed_border=-1,
    pos_weight=-1,
    debug=False)

probe_test_cfg = dict(
    nms_pre=2000,
    min_bbox_size=0,
    score_thr=0.05,
    nms=dict(type='nms_rotated', iou_threshold=0.1),
    max_per_img=2000)

model = dict(
    _delete_=True,
    type='ReDetSelfDistillRE',
    teacher_detector=copy.deepcopy(teacher_detector_template),
    student_detector=copy.deepcopy(teacher_detector_template),
    teacher_ckpt=None,
    student_ckpt=None,
    init_student_from_teacher=True,
    probe_enabled=True,
    probe_source=probe_source,
    probe_detach_backbone=probe_detach_backbone,
    probe_sup_weight=1.0,
    probe_neck=dict(
        type='C3ProbeNeck',
        in_channels=256,
        out_channels=256,
        num_outs=5,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU')),
    probe_head=dict(
        type='mmdet.RetinaHead',
        num_classes=1,
        in_channels=256,
        stacked_convs=4,
        feat_channels=256,
        train_cfg=probe_train_cfg,
        test_cfg=probe_test_cfg,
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
    kd_cfg=dict(
        temperature=2.0,
        gamma_cls=0.5,
        gamma_bbox=0.05,
        gamma_feat=0.1,
        reg_conf_thr=0.2,
        beta=1.0,
        feat_level=0,
        start_epoch=kd_start_epoch,
        warmup_epochs=kd_warmup_epochs),
    ratio_cfg=dict(
        ema_m=0.1,
        tau=0.5,
        margin=0.5,
        rho=0.2,
        eps=1e-6,
        gaussian_mu=ratio_gaussian_mu,
        gaussian_sigma=ratio_gaussian_sigma),
    re_consistency_cfg=dict(
        enabled=True,
        conf_thr=0.6,
        topM=20,
        kappa=0.25,
        eta=0.5,
        use_sym=False,
        min_bbox_size=keep_shape_min_bbox_size,
        start_epoch=re_start_epoch,
        warmup_epochs=re_warmup_epochs),
    early_exit_cfg=dict(enabled=False),
    inference_branch='teacher')

model['teacher_detector'] = copy.deepcopy(model['teacher_detector'])
model['student_detector'] = copy.deepcopy(model['student_detector'])
model['teacher_detector']['backbone']['init_cfg'] = None
model['student_detector']['backbone']['init_cfg'] = None

train_pipeline = [
    dict(
        type='mmdet.LoadImageFromFile',
        backend_args=base_backend_args),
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
        angle_range=keep_shape_angle_range,
        angle_version='le90',
        min_bbox_size=keep_shape_min_bbox_size),
    dict(type='PackDualViewDetInputs')
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='dota/mAP',
        rule='greater',
        max_keep_ckpts=5))
