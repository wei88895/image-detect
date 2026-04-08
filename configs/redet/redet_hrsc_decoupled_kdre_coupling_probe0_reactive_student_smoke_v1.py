_base_ = ['./redet_hrsc_decoupled_kdre_coupling_probe0_reactive_student_formal_v1.py']

experiment_name = 'redet_hrsc_decoupled_kdre_coupling_probe0_reactive_student_smoke_v1'

train_cfg = dict(max_epochs=1, val_interval=1)

model = dict(
    kd_cfg=dict(start_epoch=1, warmup_epochs=1),
    re_consistency_cfg=dict(start_epoch=1, warmup_epochs=1),
    coupling_cfg=dict(start_epoch=1, warmup_epochs=1))

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=list(range(16))))
val_dataloader = dict(
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=list(range(8))))
test_dataloader = dict(
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=list(range(8))))

default_hooks = dict(
    checkpoint=dict(interval=1, save_best='dota/mAP', rule='greater',
                    max_keep_ckpts=2))

work_dir = f'work_dirs/{experiment_name}'
