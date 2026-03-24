# Copyright (c) OpenMMLab. All rights reserved.
from .aqe_distribution_loss import AQEDistributionLoss
from .convex_giou_loss import BCConvexGIoULoss, ConvexGIoULoss
from .gaussian_dist_loss import GDLoss
from .gaussian_dist_loss_v1 import GDLoss_v1
from .h2rbox_consistency_loss import H2RBoxConsistencyLoss
from .h2rbox_v2_consistency_loss import H2RBoxV2ConsistencyLoss
from .kf_iou_loss import KFLoss
from .rotated_iou_loss import RotatedIoULoss
from .self_distill_losses import (angle_distill_loss, feature_l2_distill_loss,
                                  sigmoid_kl_distill_loss,
                                  weighted_smooth_l1_distill_loss)
from .smooth_focal_loss import SmoothFocalLoss
from .spatial_border_loss import SpatialBorderLoss

__all__ = [
    'AQEDistributionLoss', 'GDLoss', 'GDLoss_v1', 'KFLoss', 'ConvexGIoULoss',
    'BCConvexGIoULoss', 'SmoothFocalLoss', 'RotatedIoULoss',
    'SpatialBorderLoss', 'H2RBoxConsistencyLoss', 'H2RBoxV2ConsistencyLoss',
    'sigmoid_kl_distill_loss', 'weighted_smooth_l1_distill_loss',
    'angle_distill_loss', 'feature_l2_distill_loss'
]
from .double_a_loss import DoubleALoss
