# Copyright (c) OpenMMLab. All rights reserved.
from mmdet.structures import DetDataSample
from mmrotate.registry import STRUCTURES

@STRUCTURES.register_module()
class RotatedDetDataSample(DetDataSample):
    """A data structure interface of rotated detection."""
    pass