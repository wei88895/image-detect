_base_ = ['./redet_dota_chain_step07_anchor_release_kdre_probe_coupling_formal5_v1.py']

experiment_name = 'redet_dota_chain_step07_anchor_release_kdre_probe_coupling_formal5_v3_safe'

# Full-chain DOTA on 8 GB VRAM needs a safer resolution than 1024x1024.
train_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args=None),
    dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
    dict(type='mmdet.Resize', scale=(800, 800), keep_ratio=True),
    dict(
        type='mmdet.RandomFlip',
        prob=0.75,
        direction=['horizontal', 'vertical', 'diagonal']),
    dict(
        type='DualViewKeepShapeRotate',
        prob=1.0,
        angle_range=180,
        angle_version='le90',
        min_bbox_size=2.0),
    dict(type='PackDualViewDetInputs')
]

val_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args=None),
    dict(type='mmdet.Resize', scale=(800, 800), keep_ratio=True),
    dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

test_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args=None),
    dict(type='mmdet.Resize', scale=(800, 800), keep_ratio=True),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

train_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(pipeline=val_pipeline))
test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(pipeline=test_pipeline))

# Formal run favors stability over heavy diagnostics.
enable_grad_diagnostics = False
enable_gate_diagnostics = False
enable_teacher_student_diagnostics = False
diagnostics_interval = 200

model = dict(
    enable_grad_diagnostics=enable_grad_diagnostics,
    enable_gate_diagnostics=enable_gate_diagnostics,
    enable_teacher_student_diagnostics=enable_teacher_student_diagnostics,
    diagnostics_interval=diagnostics_interval,
    coupling_cfg=dict(
        enabled=True,
        start_epoch=0,
        warmup_epochs=0,
        stop_epoch=None,
        max_instances=64))

experiment_meta = dict(
    experiment_name=experiment_name,
    method_name='dota_chain_step07_anchor_release_kdre_probe_coupling_formal5_v3_safe',
    enable_grad_diagnostics=enable_grad_diagnostics,
    enable_gate_diagnostics=enable_gate_diagnostics,
    enable_teacher_student_diagnostics=enable_teacher_student_diagnostics)

work_dir = f'work_dirs/{experiment_name}'
