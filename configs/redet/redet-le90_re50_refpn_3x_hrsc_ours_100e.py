_base_ = ['./redet-le90_re50_refpn_3x_hrsc_ours.py']

model = dict(
    teacher_ckpt='checkpoints/redet_re50_refpn_3x_hrsc_le90-241e217b.pth',
    student_ckpt='checkpoints/redet_re50_refpn_3x_hrsc_le90-241e217b.pth',
    inference_branch='student',
    kd_cfg=dict(start_epoch=1, warmup_epochs=1),
    re_consistency_cfg=dict(start_epoch=1, warmup_epochs=1))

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

train_dataloader = dict(batch_size=2, num_workers=0, persistent_workers=False)
val_dataloader = dict(num_workers=0, persistent_workers=False)
test_dataloader = val_dataloader

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=5,
        save_best='dota/mAP',
        rule='greater',
        max_keep_ckpts=10))

work_dir = 'work_dirs/redet_ours_100e'
