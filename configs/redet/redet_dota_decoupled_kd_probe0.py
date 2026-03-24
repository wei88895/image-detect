_base_ = ['./redet-le90_re50_refpn_100e_dota_ablation_formal_wrapper.py']

experiment_name = 'redet_dota_decoupled_kd_probe0'
use_teacher_student_decouple = True
use_kd = True
use_re = False
use_probe = False
ratio_gate_mode = 'gaussian'

model = dict(
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    probe_enabled=use_probe,
    ratio_gate_mode=ratio_gate_mode)

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    use_probe=use_probe,
    ratio_gate_mode=ratio_gate_mode)

work_dir = f'work_dirs/{experiment_name}'
