_base_ = ['./redet_dota_chain_step02_decoupled_smoke.py']

experiment_name = 'redet_dota_chain_step03_anchor_release_smoke'
teacher_stability_enabled = True
teacher_stability_min_anchor_iter = 1
teacher_stability_downturn_margin = 0.0
teacher_stability_downturn_patience = 1
teacher_release_enabled = True
teacher_release_base_momentum = 0.999
enable_teacher_student_diagnostics = True
diagnostics_interval = 10

model = dict(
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
    method_name='dota_chain_step03_anchor_release',
    chain_stage='anchor_release',
    teacher_stability_enabled=teacher_stability_enabled,
    teacher_release_enabled=teacher_release_enabled,
    enable_teacher_student_diagnostics=enable_teacher_student_diagnostics,
    diagnostics_interval=diagnostics_interval)

work_dir = f'work_dirs/{experiment_name}'
