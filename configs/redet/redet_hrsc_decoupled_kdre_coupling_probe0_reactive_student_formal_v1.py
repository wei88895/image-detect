_base_ = ['./redet-le90_re50_refpn_3x_hrsc_ablation_wrapper.py']

experiment_name = 'redet_hrsc_decoupled_kdre_coupling_probe0_reactive_student_formal_v1'

use_teacher_student_decouple = True
use_kd = True
use_re = True
use_coupling = True
use_probe = False
re_target_branch = 'student'

coupling_start_epoch = 10
coupling_warmup_epochs = 5

model = dict(
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    use_coupling=use_coupling,
    probe_enabled=use_probe,
    re_target_branch=re_target_branch,
    coupling_cfg=dict(
        enabled=use_coupling,
        start_epoch=coupling_start_epoch,
        warmup_epochs=coupling_warmup_epochs))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=use_teacher_student_decouple,
    use_kd=use_kd,
    use_re=use_re,
    use_coupling=use_coupling,
    use_probe=use_probe,
    re_target_branch=re_target_branch)

train_dataloader = dict(batch_size=4, num_workers=0, persistent_workers=False)
work_dir = f'work_dirs/{experiment_name}'
