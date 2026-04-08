import copy

_base_ = ['./redet-le90_re50_refpn_3x_hrsc_ablation_common.py']


def _load_redet_base():
    from mmengine.config import Config
    base_cfg = Config.fromfile('configs/redet/redet-le90_re50_refpn_3x_hrsc.py')
    return copy.deepcopy(base_cfg.model), base_cfg.get('backend_args', None)


student_detector_template, base_backend_args = _load_redet_base()
del _load_redet_base

# Keep the checkpoint path local to this config so MMEngine inheritance does
# not depend on Python variable leakage from the base config.
pretrained_detector_ckpt = 'checkpoints/redet_re50_refpn_3x_hrsc_le90-241e217b.pth'
experiment_name = 'redet_ablation_wrapper'
use_teacher_student_decouple = True
use_kd = False
use_re = False
use_coupling = False
use_probe = False
probe_source = 'neck_p3'
probe_detach_backbone = True
ratio_gate_mode = 'off'
re_target_branch = 'student'
strict_re_semantics = False
re_zero_warn_patience = 3
re_zero_warn_threshold = 1e-8
enable_grad_diagnostics = False
enable_gate_diagnostics = False
enable_teacher_student_diagnostics = False
diagnostics_interval = 50
teacher_stability_enabled = False
teacher_stability_min_anchor_iter = 0
teacher_stability_downturn_margin = 0.01
teacher_stability_downturn_patience = 10
teacher_release_enabled = True
teacher_release_base_momentum = 0.999
algorithm_chain_enabled = False
algorithm_chain_strict = False

teacher_ckpt = pretrained_detector_ckpt
student_ckpt = None
init_student_from_teacher = True

kd_start_epoch = 5
kd_warmup_epochs = 5
kd_stop_epoch = None
re_start_epoch = 10
re_warmup_epochs = 5
re_stop_epoch = None
re_scale_min = None
re_scale_max = None
re_loss_normalizer = 'none'
coupling_start_epoch = 10
coupling_warmup_epochs = 5
coupling_stop_epoch = None
coupling_scale_min = None
coupling_scale_max = None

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
    teacher_detector=copy.deepcopy(student_detector_template),
    student_detector=copy.deepcopy(student_detector_template),
    teacher_ckpt=teacher_ckpt,
    student_ckpt=student_ckpt,
    init_student_from_teacher=init_student_from_teacher,
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    use_coupling=use_coupling,
    re_target_branch=re_target_branch,
    strict_re_semantics=strict_re_semantics,
    re_zero_warn_patience=re_zero_warn_patience,
    re_zero_warn_threshold=re_zero_warn_threshold,
    probe_enabled=use_probe,
    enable_grad_diagnostics=enable_grad_diagnostics,
    enable_gate_diagnostics=enable_gate_diagnostics,
    enable_teacher_student_diagnostics=enable_teacher_student_diagnostics,
    diagnostics_interval=diagnostics_interval,
    probe_source=probe_source,
    probe_detach_backbone=probe_detach_backbone,
    probe_sup_weight=1.0,
    ratio_gate_mode=ratio_gate_mode,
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
        warmup_epochs=kd_warmup_epochs,
        stop_epoch=kd_stop_epoch),
    ratio_cfg=dict(
        ema_m=0.1,
        tau=0.5,
        margin=0.5,
        rho=0.2,
        eps=1e-6,
        gaussian_mu=0.0,
        gaussian_sigma=1.0),
    teacher_stability_cfg=dict(
        enabled=teacher_stability_enabled,
        bootstrap_mode='frozen_teacher',
        min_anchor_iter=teacher_stability_min_anchor_iter,
        downturn_margin=teacher_stability_downturn_margin,
        downturn_patience=teacher_stability_downturn_patience,
        release_enabled=teacher_release_enabled,
        release_base_momentum=teacher_release_base_momentum),
    algorithm_chain_cfg=dict(
        enabled=algorithm_chain_enabled,
        strict=algorithm_chain_strict),
    re_consistency_cfg=dict(
        enabled=True,
        conf_thr=0.6,
        topM=20,
        kappa=0.25,
        eta=0.5,
        use_sym=False,
        min_bbox_size=2.0,
        loss_normalizer=re_loss_normalizer,
        scale_min=re_scale_min,
        scale_max=re_scale_max,
        start_epoch=re_start_epoch,
        warmup_epochs=re_warmup_epochs,
        stop_epoch=re_stop_epoch),
    coupling_cfg=dict(
        enabled=use_coupling,
        roi_stage=-1,
        hidden_dim=128,
        max_instances=128,
        min_aspect_ratio=1.0,
        aspect_ratio_kappa=1.0,
        aspect_ratio_a=4.0,
        aspect_ratio_r0=3.0,
        gate_tau=2.0,
        gate_floor=0.2,
        smooth_l1_beta=0.25,
        gamma_pa=1.0,
        gamma_ap=1.0,
        gamma_cons=0.5,
        scale_min=coupling_scale_min,
        scale_max=coupling_scale_max,
        start_epoch=coupling_start_epoch,
        warmup_epochs=coupling_warmup_epochs,
        stop_epoch=coupling_stop_epoch),
    early_exit_cfg=dict(enabled=False),
    inference_branch='student')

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
        angle_range=180,
        angle_version='le90',
        min_bbox_size=2.0),
    dict(type='PackDualViewDetInputs')
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
