_base_ = ['./redet-le90_re50_refpn_100e_dota_ablation_wrapper.py']

experiment_name = 'redet_dota_anchor_release_kd_probe0_smoke'
use_teacher_student_decouple = True
use_kd = True
use_re = False
use_probe = False
ratio_gate_mode = 'off'
teacher_stability_enabled = True
teacher_stability_min_anchor_iter = 1
teacher_stability_downturn_margin = 0.0
teacher_stability_downturn_patience = 1
teacher_release_enabled = True
teacher_release_base_momentum = 0.999
enable_teacher_student_diagnostics = True
diagnostics_interval = 1

model = dict(
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    probe_enabled=use_probe,
    ratio_gate_mode=ratio_gate_mode,
    enable_teacher_student_diagnostics=enable_teacher_student_diagnostics,
    diagnostics_interval=diagnostics_interval,
    teacher_stability_cfg=dict(
        enabled=teacher_stability_enabled,
        bootstrap_mode='frozen_teacher',
        min_anchor_iter=teacher_stability_min_anchor_iter,
        downturn_margin=teacher_stability_downturn_margin,
        downturn_patience=teacher_stability_downturn_patience,
        release_enabled=teacher_release_enabled,
        release_base_momentum=teacher_release_base_momentum))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    use_probe=use_probe,
    ratio_gate_mode=ratio_gate_mode,
    teacher_stability_enabled=teacher_stability_enabled,
    teacher_release_enabled=teacher_release_enabled)

train_cfg = dict(max_epochs=1, val_interval=1)
work_dir = f'work_dirs/{experiment_name}'
