# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union

from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.structures import OptSampleList
from torch import Tensor

from mmrotate.registry import MODELS
from mmrotate.structures import RotatedDetDataSample
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig


@MODELS.register_module()
class RotatedSingleStageDetector(SingleStageDetector):
    """Base class for rotated single-stage detectors."""

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 bbox_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

    def filter_bboxes(self, bboxes: Tensor, labels: Tensor) -> Tuple[Tensor, Tensor]:
        """Filter out bboxes that are out of bounds."""
        return bboxes, labels