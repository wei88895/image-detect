# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from mmrotate.registry import MODELS


@MODELS.register_module()
class AQEDistributionLoss(nn.Module):
    """AQE distribution loss with periodic Gaussian and CE over angle bins.

    Args:
        num_bins (int, optional): Number of bins in one period.
        bin_size (float, optional): Bin step size in the same unit as angles.
        angle_period (float, optional): Period of the angle domain.
        sigma_is_std (bool): If True, square pred_sigma to get variance.
        eps (float): Epsilon for numerical stability.
        reduction (str): "none", "mean" or "sum".
        loss_weight (float): Loss weight.
    """

    def __init__(self,
                 num_bins: Optional[int] = 180,
                 bin_size: Optional[float] = None,
                 angle_period: Optional[float] = None,
                 sigma_is_std: bool = False,
                 eps: float = 1e-6,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.bin_size = bin_size
        self.angle_period = angle_period
        self.sigma_is_std = sigma_is_std
        self.eps = eps
        self.reduction = reduction
        self.loss_weight = loss_weight

    def _resolve_bins(self, angle_period: float) -> tuple[int, float]:
        if self.bin_size is None:
            num_bins = int(self.num_bins) if self.num_bins is not None else 180
            bin_size = angle_period / float(num_bins)
        else:
            bin_size = float(self.bin_size)
            if self.num_bins is None:
                num_bins = int(round(angle_period / bin_size))
            else:
                num_bins = int(self.num_bins)
        if num_bins <= 0:
            raise ValueError('num_bins must be positive.')
        return num_bins, bin_size

    @staticmethod
    def _periodic_distance(a: torch.Tensor,
                           b: torch.Tensor,
                           period: Optional[float]) -> torch.Tensor:
        diff = (a - b).abs()
        if period is None:
            return diff
        diff = torch.remainder(diff, period)
        return torch.minimum(diff, period - diff)

    def forward(self,
                pred_mu: torch.Tensor,
                pred_sigma: torch.Tensor,
                target_angle: torch.Tensor,
                weight: Optional[torch.Tensor] = None,
                avg_factor: Optional[float] = None,
                reduction_override: Optional[str] = None,
                angle_period: Optional[float] = None,
                **kwargs) -> torch.Tensor:
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = reduction_override if reduction_override else self.reduction

        period = angle_period if angle_period is not None else self.angle_period
        if period is None:
            raise ValueError('angle_period must be provided for AQE loss.')

        pred_mu = pred_mu.reshape(-1, 1)
        pred_sigma = pred_sigma.reshape(-1, 1)
        target_angle = target_angle.reshape(-1, 1)
        if weight is not None:
            weight = weight.reshape(-1)

        if pred_mu.numel() == 0:
            return pred_mu.sum() * 0.0

        num_bins, bin_size = self._resolve_bins(period)
        centers = torch.arange(
            num_bins, device=pred_mu.device, dtype=pred_mu.dtype) * bin_size

        diff = self._periodic_distance(pred_mu, centers, period)
        sigma2 = pred_sigma.pow(2) if self.sigma_is_std else pred_sigma
        sigma2 = sigma2.clamp_min(self.eps)
        logits = -0.5 * (diff * diff) / sigma2
        log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)

        diff_gt = self._periodic_distance(target_angle, centers, period)
        target_idx = diff_gt.argmin(dim=1)
        loss = -log_probs.gather(1, target_idx.view(-1, 1)).squeeze(1)

        if weight is not None:
            loss = loss * weight

        if reduction == 'sum':
            loss = loss.sum()
        elif reduction == 'mean':
            if avg_factor is not None:
                denom = max(float(avg_factor), self.eps)
                loss = loss.sum() / denom
            elif weight is not None:
                denom = weight.sum().clamp_min(self.eps)
                loss = loss.sum() / denom
            else:
                loss = loss.mean()

        return loss * self.loss_weight
