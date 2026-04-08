_base_ = ['./redet_dota_plain_probe0.py']

experiment_name = 'redet_dota_chain_step01_plain_smoke'

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name='dota_chain_step01_plain',
    chain_stage='plain')

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=1, val_interval=1)

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=10),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='dota/mAP',
        rule='greater',
        max_keep_ckpts=1))

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=32))

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=8))

test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=8))

work_dir = f'work_dirs/{experiment_name}'
