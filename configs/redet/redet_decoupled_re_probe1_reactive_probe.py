_base_ = ['./redet_decoupled_re_probe1.py']

experiment_name = 'redet_decoupled_re_probe1_reactive_probe'

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=True,
    use_kd=False,
    use_re=True,
    re_target_branch='probe',
    re_requested=True,
    re_active=True,
    re_inactive_reason=None,
    use_probe=True,
    ratio_gate_mode='gaussian',
    enable_grad_diagnostics=True,
    enable_gate_diagnostics=True,
    enable_teacher_student_diagnostics=True,
    diagnostics_interval=200)

model = dict(
    re_target_branch='probe',
    enable_grad_diagnostics=True,
    enable_gate_diagnostics=True,
    enable_teacher_student_diagnostics=True,
    diagnostics_interval=200)

work_dir = f'work_dirs/{experiment_name}'
