_base_ = ['./redet_dota_chain_step05_anchor_release_kdre_smoke.py']

experiment_name = 'redet_dota_chain_step06_anchor_release_kdre_probe_smoke'
use_probe = True

model = dict(
    probe_enabled=use_probe)

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name='dota_chain_step06_anchor_release_kdre_probe',
    chain_stage='anchor_release_kdre_probe',
    use_probe=use_probe)

work_dir = f'work_dirs/{experiment_name}'
