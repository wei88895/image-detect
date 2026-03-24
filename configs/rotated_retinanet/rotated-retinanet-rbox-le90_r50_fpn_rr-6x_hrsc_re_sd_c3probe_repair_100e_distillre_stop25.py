_base_ = [
    './rotated-retinanet-rbox-le90_r50_fpn_rr-6x_hrsc_re_sd_c3probe_repair_100e.py'
]

model = dict(
    distill_cfg=dict(end_epoch=25),
    re_consistency_cfg=dict(end_epoch=25))
