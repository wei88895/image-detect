# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional, Tuple

import torch
from torch import Tensor
from mmdet.models.roi_heads.bbox_heads import BBoxHead
from mmdet.utils import ConfigType, InstanceList

from mmrotate.registry import MODELS


@MODELS.register_module()
class RotatedBBoxHead(BBoxHead):
    """Rotated Bbox Head."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # MMRotate 1.x 的基类通常直接继承 MMDetection 的 BBoxHead
        # 并注册到 MMRotate 的 MODELS 里
        # 具体的推理逻辑由各个子类（如您的 AQEHead）或者 bbox_coder 处理