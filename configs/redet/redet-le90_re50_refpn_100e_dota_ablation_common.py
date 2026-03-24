_base_ = ['./redet-le90_re50_refpn_1x_dota.py']

experiment_name = 'redet_dota_ablation'
experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=None,
    use_kd=None,
    use_re=None,
    probe_enabled=None,
    re_target_branch='probe',
    re_requested=None,
    re_active=None,
    re_inactive_reason=None,
    strict_re_semantics=False,
    re_zero_warn_patience=3,
    re_zero_warn_threshold=1e-8,
    use_probe=None,
    ratio_gate_mode='unknown',
    enable_grad_diagnostics=False,
    enable_gate_diagnostics=False,
    enable_teacher_student_diagnostics=False,
    diagnostics_interval=50,
    benchmark_mode='end_to_end')

load_from = None

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=100, val_interval=5)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0 / 3,
        by_epoch=False,
        begin=0,
        end=500),
    dict(
        type='MultiStepLR',
        begin=0,
        end=100,
        by_epoch=True,
        milestones=[67, 92],
        gamma=0.1)
]

train_dataloader = dict(batch_size=2, num_workers=2, persistent_workers=True)
val_dataloader = dict(num_workers=2, persistent_workers=True)
test_dataloader = val_dataloader

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=5,
        save_best='dota/mAP',
        rule='greater',
        max_keep_ckpts=10))

custom_hooks = [
    dict(type='ExperimentArtifactHook'),
    dict(type='DiagnosticsArtifactHook'),
]

work_dir = f'work_dirs/{experiment_name}'
