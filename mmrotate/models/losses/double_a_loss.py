import torch
import torch.nn as nn
import math
from mmrotate.registry import MODELS

@MODELS.register_module()
class DoubleALoss(nn.Module):
    def __init__(self, reduction='mean', loss_weight=1.0):
        super(DoubleALoss, self).__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        # 论文最优参数
        self.lambda_g = -3.386
        self.zeta_g = -0.044

    def forward(self, pred_mu, pred_sigma, target_angle, w, h):
        # 1. 计算长宽比权重 (Aspect-ratio Weight)
        r = torch.max(w / h, h / w)
        as_weight = torch.exp(self.lambda_g * torch.pow(r - self.zeta_g, 2))
        
        # 2. 计算分布损失 (NLL)
        diff = torch.abs(pred_mu - target_angle)
        # 处理周期性: min(|diff|, pi - |diff|)
        periodic_diff = torch.min(diff, math.pi - diff)
        
        loss_dist = torch.log(pred_sigma + 1e-6) + \
                    (periodic_diff ** 2) / (2 * (pred_sigma ** 2) + 1e-6)
        
        final_loss = as_weight * loss_dist
        
        if self.reduction == 'mean':
            return final_loss.mean() * self.loss_weight
        return final_loss.sum() * self.loss_weight