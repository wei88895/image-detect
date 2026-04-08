# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def _reduce_weighted_loss(loss: Tensor,
                          weight: Optional[Tensor] = None,
                          eps: float = 1e-6) -> Tensor:
    """Average a loss tensor with optional per-sample weights."""
    if weight is None:
        return loss.mean() if loss.numel() > 0 else loss.sum()
    weight = weight.reshape(loss.shape[0], *([1] * (loss.dim() - 1)))
    weighted = loss * weight
    return weighted.sum() / weight.sum().clamp_min(eps)


def sigmoid_kl_distill_loss(student_logits: Tensor,
                            teacher_logits: Tensor,
                            temperature: float = 2.0,
                            weight: Optional[Tensor] = None,
                            eps: float = 1e-6) -> Tensor:
    """Binary KL divergence for sigmoid-based dense classification heads."""
    teacher_prob = torch.sigmoid(teacher_logits / temperature)
    student_log_prob = F.logsigmoid(student_logits / temperature)
    student_log_inv_prob = F.logsigmoid(-student_logits / temperature)
    teacher_inv_prob = (1. - teacher_prob).clamp_min(eps)
    teacher_prob = teacher_prob.clamp_min(eps)
    loss = teacher_prob * (teacher_prob.log() - student_log_prob)
    loss = loss + teacher_inv_prob * (
        teacher_inv_prob.log() - student_log_inv_prob)
    return _reduce_weighted_loss(loss, weight) * (temperature**2)


def weighted_smooth_l1_distill_loss(student: Tensor,
                                    teacher: Tensor,
                                    weight: Optional[Tensor] = None,
                                    beta: float = 1.0) -> Tensor:
    """Smooth-L1 distillation with optional scalar weights."""
    loss = F.smooth_l1_loss(student, teacher, beta=beta, reduction='none')
    return _reduce_weighted_loss(loss, weight)


def angle_distill_loss(student_angle: Tensor,
                       teacher_angle: Tensor,
                       angle_version: str = 'le90',
                       weight: Optional[Tensor] = None) -> Tensor:
    """Distill rotation angles with a periodic vector representation."""
    periodic_factor = 1.0 if angle_version == 'r360' else 2.0
    student_vec = torch.stack([
        torch.cos(periodic_factor * student_angle),
        torch.sin(periodic_factor * student_angle)
    ],
                              dim=-1)
    teacher_vec = torch.stack([
        torch.cos(periodic_factor * teacher_angle),
        torch.sin(periodic_factor * teacher_angle)
    ],
                              dim=-1)
    return weighted_smooth_l1_distill_loss(student_vec, teacher_vec, weight)


def periodic_angle_embedding(angle: Tensor,
                             angle_version: str = 'le90') -> Tensor:
    """Encode angles with a periodic vector representation."""
    periodic_factor = 1.0 if angle_version == 'r360' else 2.0
    return torch.stack([
        torch.cos(periodic_factor * angle),
        torch.sin(periodic_factor * angle)
    ],
                       dim=-1)


def normalized_box_xywh(boxes: Tensor,
                        img_wh: Tensor,
                        eps: float = 1e-6) -> Tensor:
    """Normalize oriented box position/scale into a stable 4D vector."""
    widths = img_wh[:, 0].clamp_min(eps)
    heights = img_wh[:, 1].clamp_min(eps)
    x = boxes[:, 0] / widths
    y = boxes[:, 1] / heights
    w = torch.log((boxes[:, 2] / widths).clamp_min(eps))
    h = torch.log((boxes[:, 3] / heights).clamp_min(eps))
    return torch.stack([x, y, w, h], dim=-1)


def weighted_vector_l2_loss(student: Tensor,
                            target: Tensor,
                            weight: Optional[Tensor] = None) -> Tensor:
    """Average L2 loss over the last dimension with optional sample weights."""
    loss = (student - target).pow(2).mean(dim=-1)
    if weight is None:
        return loss.mean() if loss.numel() > 0 else loss.sum()
    weighted = loss * weight
    return weighted.sum() / weight.sum().clamp_min(1e-6)


def weighted_vector_smooth_l1_loss(student: Tensor,
                                   target: Tensor,
                                   weight: Optional[Tensor] = None,
                                   beta: float = 1.0) -> Tensor:
    """Average Smooth-L1 loss over the last dimension with sample weights."""
    loss = F.smooth_l1_loss(student, target, beta=beta, reduction='none')
    loss = loss.mean(dim=-1)
    if weight is None:
        return loss.mean() if loss.numel() > 0 else loss.sum()
    weighted = loss * weight
    return weighted.sum() / weight.sum().clamp_min(1e-6)


def feature_l2_distill_loss(student_feat: Tensor,
                            teacher_feat: Tensor,
                            weight: Optional[Tensor] = None) -> Tensor:
    """L2 feature distillation over dense feature maps."""
    loss = (student_feat - teacher_feat)**2
    if weight is None:
        return loss.mean()
    while weight.dim() < loss.dim():
        weight = weight.unsqueeze(-1)
    return (loss * weight).sum() / weight.sum().clamp_min(1e-6)
