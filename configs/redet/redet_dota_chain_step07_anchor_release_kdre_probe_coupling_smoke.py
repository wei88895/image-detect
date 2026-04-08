_base_ = ['./redet_dota_chain_step06_anchor_release_kdre_probe_smoke.py']

experiment_name = 'redet_dota_chain_step07_anchor_release_kdre_probe_coupling_smoke'
use_coupling = True

model = dict(
    use_coupling=use_coupling,
    coupling_cfg=dict(
        enabled=True,
        start_epoch=0,
        warmup_epochs=0,
        stop_epoch=None))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name='dota_chain_step07_anchor_release_kdre_probe_coupling',
    chain_stage='anchor_release_kdre_probe_coupling',
    use_coupling=use_coupling)

work_dir = f'work_dirs/{experiment_name}'
