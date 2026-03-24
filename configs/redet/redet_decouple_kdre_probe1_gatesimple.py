_base_ = ['./redet_decouple_kdre_probe1.py']

experiment_name = 'redet_decouple_kdre_probe1_gatesimple'

model = dict(ratio_gate_mode='simple')

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=True,
    use_kd=True,
    use_re=True,
    use_probe=True,
    ratio_gate_mode='simple')
work_dir = f'work_dirs/{experiment_name}'
