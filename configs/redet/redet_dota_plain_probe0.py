_base_ = ['./redet-le90_re50_refpn_100e_dota_ablation_common.py']

experiment_name = 'redet_dota_plain_probe0'

model = dict(
    backbone=dict(
        init_cfg=None,
    ))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name=experiment_name,
    use_teacher_student_decouple=False,
    use_kd=False,
    use_re=False,
    use_probe=False,
    ratio_gate_mode='off')

load_from = 'checkpoints/redet_re50_fpn_1x_dota_le90-724ab2da.pth'

work_dir = f'work_dirs/{experiment_name}'
