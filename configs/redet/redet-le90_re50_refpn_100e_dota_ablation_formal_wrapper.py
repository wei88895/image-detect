_base_ = ['./redet-le90_re50_refpn_100e_dota_ablation_wrapper.py']

# Use the official DOTA ReDet detector checkpoint as the shared initialization
# point for formal DOTA self-distillation/RE runs, while leaving the legacy
# smoke wrapper behavior unchanged.
dota_pretrained_detector_ckpt = 'checkpoints/redet_re50_fpn_1x_dota_le90-724ab2da.pth'

model = dict(
    teacher_ckpt=dota_pretrained_detector_ckpt,
    student_ckpt=None,
    init_student_from_teacher=True)
