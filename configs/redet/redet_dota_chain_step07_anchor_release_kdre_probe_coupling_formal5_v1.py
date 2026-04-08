_base_ = ['./redet-le90_re50_refpn_100e_dota_ablation_formal_wrapper.py']

experiment_name = 'redet_dota_chain_step07_anchor_release_kdre_probe_coupling_formal5_v1'

use_teacher_student_decouple = True
teacher_stability_enabled = True
teacher_stability_min_anchor_iter = 1
teacher_stability_downturn_margin = 0.0
teacher_stability_downturn_patience = 1
teacher_release_enabled = True
teacher_release_base_momentum = 0.999

use_kd = True
use_re = True
use_probe = True
use_coupling = True
re_target_branch = 'student'
ratio_gate_mode = 'gaussian'

enable_grad_diagnostics = True
enable_gate_diagnostics = True
enable_teacher_student_diagnostics = True
diagnostics_interval = 50

algorithm_chain_enabled = True
algorithm_chain_strict = True

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=5, val_interval=1)

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=20),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='dota/mAP',
        rule='greater',
        max_keep_ckpts=5))

train_dataloader = dict(batch_size=1)
val_dataloader = dict(batch_size=1)
test_dataloader = dict(batch_size=1)

model = dict(
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    re_target_branch=re_target_branch,
    probe_enabled=use_probe,
    use_coupling=use_coupling,
    ratio_gate_mode=ratio_gate_mode,
    enable_grad_diagnostics=enable_grad_diagnostics,
    enable_gate_diagnostics=enable_gate_diagnostics,
    enable_teacher_student_diagnostics=enable_teacher_student_diagnostics,
    diagnostics_interval=diagnostics_interval,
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
    kd_cfg=dict(
        start_epoch=0,
        warmup_epochs=0,
        stop_epoch=None),
    re_consistency_cfg=dict(
        enabled=True,
        start_epoch=0,
        warmup_epochs=0,
        stop_epoch=None),
    coupling_cfg=dict(
        enabled=True,
        start_epoch=0,
        warmup_epochs=0,
        stop_epoch=None))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name='dota_chain_step07_anchor_release_kdre_probe_coupling_formal5',
    chain_stage='anchor_release_kdre_probe_coupling',
    use_teacher_student_decouple=use_teacher_student_decouple,
    teacher_stability_enabled=teacher_stability_enabled,
    teacher_release_enabled=teacher_release_enabled,
    use_kd=use_kd,
    use_re=use_re,
    use_probe=use_probe,
    use_coupling=use_coupling,
    re_target_branch=re_target_branch,
    ratio_gate_mode=ratio_gate_mode,
    enable_grad_diagnostics=enable_grad_diagnostics,
    enable_gate_diagnostics=enable_gate_diagnostics,
    enable_teacher_student_diagnostics=enable_teacher_student_diagnostics,
    diagnostics_interval=diagnostics_interval,
    algorithm_chain_enabled=algorithm_chain_enabled,
    algorithm_chain_strict=algorithm_chain_strict)

work_dir = f'work_dirs/{experiment_name}'
