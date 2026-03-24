_base_ = ['./redet_decoupled_kdre_probe0.py']

experiment_name = 'redet_decoupled_kdre_probe0_reactive_student'

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=True,
    use_kd=True,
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
    diagnostics_interval=200)

model = dict(
    re_target_branch='student',
    enable_grad_diagnostics=True,
    enable_gate_diagnostics=True,
    enable_teacher_student_diagnostics=True,
    diagnostics_interval=200)

work_dir = f'work_dirs/{experiment_name}'
