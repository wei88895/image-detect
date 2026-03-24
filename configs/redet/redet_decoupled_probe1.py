_base_ = ['./redet_decouple_probe1.py']

experiment_name = 'redet_decoupled_probe1'

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=True,
    use_kd=False,
    use_re=False,
    use_probe=True,
    ratio_gate_mode='off')

work_dir = f'work_dirs/{experiment_name}'
