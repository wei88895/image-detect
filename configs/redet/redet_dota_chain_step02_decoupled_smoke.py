_base_ = ['./redet-le90_re50_refpn_100e_dota_ablation_formal_wrapper.py']

experiment_name = 'redet_dota_chain_step02_decoupled_smoke'
use_teacher_student_decouple = True
use_kd = False
use_re = False
use_probe = False
use_coupling = False
ratio_gate_mode = 'off'
re_target_branch = 'student'
algorithm_chain_enabled = True
algorithm_chain_strict = True

model = dict(
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    use_coupling=use_coupling,
    probe_enabled=use_probe,
    ratio_gate_mode=ratio_gate_mode,
    re_target_branch=re_target_branch,
    algorithm_chain_cfg=dict(
        enabled=algorithm_chain_enabled,
        strict=algorithm_chain_strict))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name='dota_chain_step02_decoupled',
    chain_stage='decoupled',
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    use_probe=use_probe,
    use_coupling=use_coupling,
    re_target_branch=re_target_branch,
    ratio_gate_mode=ratio_gate_mode,
    algorithm_chain_enabled=algorithm_chain_enabled,
    algorithm_chain_strict=algorithm_chain_strict)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=1, val_interval=1)

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=10),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='dota/mAP',
        rule='greater',
        max_keep_ckpts=1))

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=32))

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=8))

test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=8))

work_dir = f'work_dirs/{experiment_name}'
