_base_ = ['./redet-le90_re50_refpn_100e_dota_ablation_wrapper.py']

experiment_name = 'redet_dota_re_probe0_reactive_student_smoke'

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=True,
    use_kd=False,
    use_re=True,
    re_target_branch='student',
    re_requested=True,
    re_active=True,
    re_inactive_reason=None,
    use_probe=False,
    ratio_gate_mode='gaussian',
    enable_grad_diagnostics=True,
    enable_gate_diagnostics=True,
    enable_teacher_student_diagnostics=True,
    diagnostics_interval=10,
    benchmark_mode='end_to_end')

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=1, val_interval=1)

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=10),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='dota/mAP',
        rule='greater',
        max_keep_ckpts=1))

model = dict(
    use_kd=False,
    use_re=True,
    re_target_branch='student',
    probe_enabled=False,
    enable_grad_diagnostics=True,
    enable_gate_diagnostics=True,
    enable_teacher_student_diagnostics=True,
    diagnostics_interval=10,
    kd_cfg=dict(
        start_epoch=0,
        warmup_epochs=0,
        stop_epoch=None),
    re_consistency_cfg=dict(
        enabled=True,
        start_epoch=0,
        warmup_epochs=0,
        stop_epoch=None))

train_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=64))

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=16))

test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=16))

work_dir = f'work_dirs/{experiment_name}'
