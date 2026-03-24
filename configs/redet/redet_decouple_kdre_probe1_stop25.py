_base_ = ['./redet_decouple_kdre_probe1.py']

experiment_name = 'redet_decouple_kdre_probe1_stop25'

model = dict(
    kd_cfg=dict(stop_epoch=25),
    re_consistency_cfg=dict(stop_epoch=25))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=True,
    use_kd=True,
    use_re=True,
    use_probe=True,
    ratio_gate_mode='gaussian',
    kd_stop_epoch=25,
    re_stop_epoch=25)
work_dir = f'work_dirs/{experiment_name}'
