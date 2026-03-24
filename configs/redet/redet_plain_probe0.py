_base_ = ['./redet-le90_re50_refpn_3x_hrsc_ablation_common.py']

experiment_name = 'redet_plain_probe0'
model = dict(
    backbone=dict(
        init_cfg=None,
    ))

# The base plain ReDet config still references a missing local backbone-only
# pretrain path. Keep plain-detector semantics and initialize from the existing
# detector checkpoint via `load_from` instead.
experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=False,
    use_kd=False,
    use_re=False,
    use_probe=False,
    ratio_gate_mode='off')
work_dir = f'work_dirs/{experiment_name}'
