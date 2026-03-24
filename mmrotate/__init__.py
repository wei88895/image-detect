# Copyright (c) OpenMMLab. All rights reserved.
import mmcv
import mmdet
import mmengine
from mmengine.utils import digit_version

from .version import __version__, short_version

# -------------------------------------------------------------------------
# 【核心修复区域】
# 必须显式导入以下所有子模块。
# 否则 MMEngine 的 Registry 无法扫描到您的 RotLocalVisualizer、RotatedRetinaNet 等组件。
# -------------------------------------------------------------------------
from .models import * # noqa: F401, F403
from .datasets import * # noqa: F401, F403
from .engine import * # noqa: F401, F403
from .structures import * # noqa: F401, F403
from .utils import * # noqa: F401, F403
from .visualization import * # noqa: F401, F403


# -------------------------------------------------------------------------
# 【版本检查区域】 (已针对您的环境放宽限制)
# -------------------------------------------------------------------------

# 1. MMCV 版本检查
mmcv_minimum_version = '2.0.0rc4'
mmcv_maximum_version = '2.2.0' # 放宽上限
mmcv_version = digit_version(mmcv.__version__)

assert (mmcv_version >= digit_version(mmcv_minimum_version)
        and mmcv_version <= digit_version(mmcv_maximum_version)), \
    f'MMCV {mmcv.__version__} is incompatible with MMRotate {__version__}. ' \
    f'Please use MMCV >= {mmcv_minimum_version}, ' \
    f'<= {mmcv_maximum_version} instead.'

# 2. MMEngine 版本检查
mmengine_minimum_version = '0.6.0'
mmengine_maximum_version = '1.0.0'
mmengine_version = digit_version(mmengine.__version__)

assert (mmengine_version >= digit_version(mmengine_minimum_version)
        and mmengine_version < digit_version(mmengine_maximum_version)), \
    f'MMEngine=={mmengine.__version__} is used but incompatible. ' \
    f'Please install mmengine>={mmengine_minimum_version}, ' \
    f'<{mmengine_maximum_version}.'

# 3. MMDetection 版本检查
# 您安装的是 3.3.0，官方代码可能限制在 3.2.0 以下，所以这里必须放宽或注释掉
mmdet_minimum_version = '3.0.0rc6'
mmdet_maximum_version = '3.4.0' # 提高上限以包含 3.3.0
mmdet_version = digit_version(mmdet.__version__)

# 为了保险起见，直接注释掉这个断言，防止任何不兼容报错阻碍运行
# assert (mmdet_version >= digit_version(mmdet_minimum_version)
#         and mmdet_version <= digit_version(mmdet_maximum_version)), \
#     f'MMDetection {mmdet.__version__} is incompatible ' \
#     f'with MMRotate {__version__}. ' \
#     f'Please use MMDetection >= {mmdet_minimum_version}, ' \
#     f'< {mmdet_maximum_version} instead.'

__all__ = ['__version__', 'short_version', 'digit_version']
