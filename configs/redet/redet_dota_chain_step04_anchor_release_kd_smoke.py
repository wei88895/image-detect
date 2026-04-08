_base_ = ['./redet_dota_chain_step03_anchor_release_smoke.py']

experiment_name = 'redet_dota_chain_step04_anchor_release_kd_smoke'
use_kd = True
ratio_gate_mode = 'gaussian'

model = dict(
    use_kd=use_kd,
    ratio_gate_mode=ratio_gate_mode,
    kd_cfg=dict(
        start_epoch=0,
        warmup_epochs=0,
        stop_epoch=None))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name='dota_chain_step04_anchor_release_kd',
    chain_stage='anchor_release_kd',
    use_kd=use_kd,
    ratio_gate_mode=ratio_gate_mode)

work_dir = f'work_dirs/{experiment_name}'
