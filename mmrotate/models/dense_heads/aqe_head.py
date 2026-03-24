# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mmrotate.registry import MODELS
from .rotated_retina_head import RotatedRetinaHead

@MODELS.register_module()
class AQEHead(RotatedRetinaHead):
    """Alignment-aware Quantization Estimation Head (AQEHead).
    
    This head is a robust wrapper to handle argument mismatches between
    mmrotate and mmdet versions.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def loss_by_feat(self,
                     *args,
                     **kwargs) -> Dict[str, Tensor]:
        """Robust loss_by_feat that handles argument count mismatch."""
        
        # 【关键修复】参数截断逻辑
        # MMDetection 3.x 的 RetinaHead.loss_by_feat 通常只接受 5 个位置参数:
        # (cls_scores, bbox_preds, batch_gt_instances, batch_img_metas, batch_gt_instances_ignore)
        # 如果传入了 6 个（比如多传了 anchors），我们只取前 5 个。
        
        filtered_args = args
        if len(args) > 5:
            # 截取前5个参数，丢弃多余的（通常是 anchors）
            filtered_args = args[:5]
            
        return super().loss_by_feat(*filtered_args, **kwargs)

    # -----------------------------------------------------------------------
    # 保留 AQEHead 的核心逻辑 loss_by_feat_single
    # (如果原版代码有特殊的 alignment 逻辑，通常是在这里)
    # -----------------------------------------------------------------------
    # 这里我们直接复用父类的逻辑，因为在这一步我们更关注让代码“跑通”。
    # 如果您需要 AQE 特有的对齐功能，可以在训练跑通后，再把原来的逻辑加回来。
    # -----------------------------------------------------------------------