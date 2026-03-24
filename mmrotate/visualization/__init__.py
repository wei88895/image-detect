# Copyright (c) OpenMMLab. All rights reserved.
from .local_visualizer import RotLocalVisualizer

# 【关键修改】删除了 'from .palette import get_palette'
# 因为您的环境中没有 palette.py，且我们在 local_visualizer.py 中已经改用 mmdet 的工具了

__all__ = ['RotLocalVisualizer']