# Copyright (c) OpenMMLab. All rights reserved.
import torch
from mmdet.models.task_modules.coders.base_bbox_coder import BaseBBoxCoder
from mmdet.structures.bbox import get_box_tensor  # 确保引入这个工具
from mmrotate.registry import TASK_UTILS
import math

@TASK_UTILS.register_module()
class DeltaXYWHAOBBoxCoder(BaseBBoxCoder):
    """Delta XYWHA OBBox coder."""

    def __init__(self,
                 target_means=(0., 0., 0., 0., 0.),
                 target_stds=(1., 1., 1., 1., 1.),
                 angle_range='oc',
                 norm_factor=None,
                 edge_swap=None,
                 proj_xy=False,
                 add_angle_to_long_edge=False):
        super().__init__()
        self.means = target_means
        self.stds = target_stds
        self.angle_range = angle_range
        self.norm_factor = norm_factor
        self.edge_swap = edge_swap
        self.proj_xy = proj_xy
        self.add_angle_to_long_edge = add_angle_to_long_edge

    @property
    def encode_size(self):
        return 5

    def encode(self, bboxes, gt_bboxes):
        """Get box regression transformation deltas."""
        # 【🔥 关键修复】把输入强制转为 Tensor，防止它是 Box 对象
        bboxes = get_box_tensor(bboxes)
        gt_bboxes = get_box_tensor(gt_bboxes)
        
        assert bboxes.size(0) == gt_bboxes.size(0)
        assert bboxes.size(-1) == 5
        assert gt_bboxes.size(-1) == 5
        encoded_bboxes = self.bbox2delta(bboxes, gt_bboxes, self.means, self.stds)
        return encoded_bboxes

    def decode(self, bboxes, pred_bboxes, max_shape=None):
        """Apply transformation `pred_bboxes` to `bboxes`."""
        # 【🔥 关键修复】把输入强制转为 Tensor
        bboxes = get_box_tensor(bboxes)
        
        assert pred_bboxes.size(0) == bboxes.size(0)
        
        # 自动补全水平 Anchor 的角度维度 (4维 -> 5维)
        if bboxes.size(-1) == 4:
            zeros = bboxes.new_zeros(bboxes.size(0), 1)
            bboxes = torch.cat([bboxes, zeros], dim=-1)
            
        decoded_bboxes = self.delta2bbox(bboxes, pred_bboxes, self.means, self.stds)
        return decoded_bboxes

    def bbox2delta(self, proposals, gt, means, stds):
        """Calculate the regression deltas."""
        proposals = proposals.float()
        gt = gt.float()
        px, py, pw, ph, pa = proposals.unbind(dim=-1)
        gx, gy, gw, gh, ga = gt.unbind(dim=-1)

        dx = (gx - px) / pw
        dy = (gy - py) / ph

        if self.proj_xy:
            dw = torch.log(gw / pw * torch.cos(ga - pa))
            dh = torch.log(gh / ph * torch.cos(ga - pa))
        else:
            dw = torch.log(gw / pw)
            dh = torch.log(gh / ph)

        da = ga - pa
        
        # angle range logic (simplified)
        if self.angle_range == 'oc':
            pass 
        elif self.angle_range == 'le90':
            pass

        deltas = torch.stack([dx, dy, dw, dh, da], dim=-1)
        
        means = deltas.new_tensor(means).unsqueeze(0)
        stds = deltas.new_tensor(stds).unsqueeze(0)
        deltas = deltas.sub_(means).div_(stds)
        return deltas

    def delta2bbox(self, rois, deltas, means, stds):
        """Apply deltas to shift/scale base boxes."""
        means = deltas.new_tensor(means).repeat(1, deltas.size(1) // 5)
        stds = deltas.new_tensor(stds).repeat(1, deltas.size(1) // 5)
        denorm_deltas = deltas * stds + means
        
        dx = denorm_deltas[:, 0::5]
        dy = denorm_deltas[:, 1::5]
        dw = denorm_deltas[:, 2::5]
        dh = denorm_deltas[:, 3::5]
        da = denorm_deltas[:, 4::5]
        
        rois = rois.to(deltas.dtype)
        # 此时 rois 已经是纯 Tensor 了，下面的切片操作不会再报错
        px = rois[:, 0].unsqueeze(1)
        py = rois[:, 1].unsqueeze(1)
        pw = rois[:, 2].unsqueeze(1)
        ph = rois[:, 3].unsqueeze(1)
        pa = rois[:, 4].unsqueeze(1)
        
        gx = px + pw * dx
        gy = py + ph * dy
        gw = pw * torch.exp(dw)
        gh = ph * torch.exp(dh)
        ga = pa + da
        
        if self.edge_swap:
            w_lt_h = gw < gh
            w_lt_h_ind = w_lt_h.nonzero(as_tuple=True)[0]
            if len(w_lt_h_ind) > 0:
                gw_clone = gw.clone()
                gw[w_lt_h_ind] = gh[w_lt_h_ind]
                gh[w_lt_h_ind] = gw_clone[w_lt_h_ind]
                ga[w_lt_h_ind] += torch.pi / 2
        
        return torch.stack([gx, gy, gw, gh, ga], dim=-1).view_as(deltas)