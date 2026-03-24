_base_ = ['./rotated-retinanet-rbox-le90_r50_fpn_rr-6x_hrsc_re_sd_c3probe_repair.py']

load_from = 'checkpoints/rotated_retinanet_obb_r50_fpn_6x_hrsc_rr_le90-ee4f18af.pth'

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=100, val_interval=5)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0 / 3,
        by_epoch=False,
        begin=0,
        end=500),
    dict(
        type='MultiStepLR',
        begin=0,
        end=100,
        by_epoch=True,
        milestones=[67, 92],
        gamma=0.1)
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=5,
        save_best='dota/mAP',
        rule='greater',
        max_keep_ckpts=5))
