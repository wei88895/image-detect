_base_ = ['./redet_decouple_kdre_probe0.py']

experiment_name = 'redet_decoupled_kdre_probe0'

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=True,
    use_kd=True,
    use_re=True,
    use_probe=False,
    ratio_gate_mode='gaussian')

work_dir = f'work_dirs/{experiment_name}'
