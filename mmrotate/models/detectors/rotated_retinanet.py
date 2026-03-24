# Copyright (c) OpenMMLab. All rights reserved.
from mmrotate.registry import MODELS
from .rotated_single_stage_detector import RotatedSingleStageDetector


@MODELS.register_module()
class RotatedRetinaNet(RotatedSingleStageDetector):
    """Implementation of Rotated RetinaNet."""

    def __init__(self,
                 backbone,
                 neck,
                 bbox_head,
                 train_cfg=None,
                 test_cfg=None,
                 data_preprocessor=None,
                 init_cfg=None):
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)