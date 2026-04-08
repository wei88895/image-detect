_base_ = ['./redet_dota_chain_step04_anchor_release_kd_smoke.py']

experiment_name = 'redet_dota_chain_step05_anchor_release_kdre_smoke'
use_re = True
re_target_branch = 'student'
enable_grad_diagnostics = True
enable_gate_diagnostics = True

model = dict(
    use_re=use_re,
    re_target_branch=re_target_branch,
    enable_grad_diagnostics=enable_grad_diagnostics,
    enable_gate_diagnostics=enable_gate_diagnostics,
    re_consistency_cfg=dict(
        enabled=True,
        start_epoch=0,
        warmup_epochs=0,
        stop_epoch=None))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name='dota_chain_step05_anchor_release_kdre',
    chain_stage='anchor_release_kdre',
    use_re=use_re,
    re_target_branch=re_target_branch,
    enable_grad_diagnostics=enable_grad_diagnostics,
    enable_gate_diagnostics=enable_gate_diagnostics)

work_dir = f'work_dirs/{experiment_name}'
