_base_ = [
    './rotated-retinanet-rbox-le90_r50_fpn_rr-6x_hrsc_re_sd_c3probe_repair_100e_distillre_stop25.py'
]

train_dataloader = dict(batch_size=4)
