_base_ = ['./redet_decouple_kd_probe1.py']

experiment_name = 'redet_decoupled_kd_probe1'

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=True,
    use_kd=True,
    use_re=False,
    use_probe=True,
    ratio_gate_mode='gaussian')

work_dir = f'work_dirs/{experiment_name}'
