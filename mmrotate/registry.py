# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.registry import (DATA_SAMPLERS as MMENGINE_DATA_SAMPLERS,
                               DATASETS as MMENGINE_DATASETS,
                               EVALUATOR as MMENGINE_EVALUATOR,
                               HOOKS as MMENGINE_HOOKS,
                               LOOPS as MMENGINE_LOOPS,
                               METRICS as MMENGINE_METRICS,
                               MODEL_WRAPPERS as MMENGINE_MODEL_WRAPPERS,
                               MODELS as MMENGINE_MODELS,
                               OPTIM_WRAPPERS as MMENGINE_OPTIM_WRAPPERS,
                               OPTIMIZERS as MMENGINE_OPTIMIZERS,
                               PARAM_SCHEDULERS as MMENGINE_PARAM_SCHEDULERS,
                               RUNNER_CONSTRUCTORS as MMENGINE_RUNNER_CONSTRUCTORS,
                               RUNNERS as MMENGINE_RUNNERS,
                               TASK_UTILS as MMENGINE_TASK_UTILS,
                               TRANSFORMS as MMENGINE_TRANSFORMS,
                               VISBACKENDS as MMENGINE_VISBACKENDS,
                               VISUALIZERS as MMENGINE_VISUALIZERS,
                               WEIGHT_INITIALIZERS as MMENGINE_WEIGHT_INITIALIZERS,
                               Registry)

# -----------------------------------------------------------------------------
# 【关键修复】定义全局作用域
# 这一行告诉 MMEngine，以下所有的组件都归属于 "mmrotate" 门下。
# 缺少这一行会导致 "Failed to search registry with scope mmrotate" 报错。
# -----------------------------------------------------------------------------
scope = 'mmrotate'

# 1. 模型相关 (Models)
MODELS = Registry('model', parent=MMENGINE_MODELS, scope=scope)
MODEL_WRAPPERS = Registry(
    'model_wrapper', parent=MMENGINE_MODEL_WRAPPERS, scope=scope)
WEIGHT_INITIALIZERS = Registry(
    'weight initializer', parent=MMENGINE_WEIGHT_INITIALIZERS, scope=scope)

# 2. 数据相关 (Data)
DATASETS = Registry('dataset', parent=MMENGINE_DATASETS, scope=scope)
DATA_SAMPLERS = Registry(
    'data sampler', parent=MMENGINE_DATA_SAMPLERS, scope=scope)
TRANSFORMS = Registry('transform', parent=MMENGINE_TRANSFORMS, scope=scope)

# 3. 运行管理 (Runners & Loops)
RUNNERS = Registry('runner', parent=MMENGINE_RUNNERS, scope=scope)
RUNNER_CONSTRUCTORS = Registry(
    'runner constructor', parent=MMENGINE_RUNNER_CONSTRUCTORS, scope=scope)
LOOPS = Registry('loop', parent=MMENGINE_LOOPS, scope=scope)
HOOKS = Registry('hook', parent=MMENGINE_HOOKS, scope=scope)

# 4. 优化器相关 (Optimizers)
OPTIMIZERS = Registry('optimizer', parent=MMENGINE_OPTIMIZERS, scope=scope)
OPTIM_WRAPPERS = Registry(
    'optim_wrapper', parent=MMENGINE_OPTIM_WRAPPERS, scope=scope)
PARAM_SCHEDULERS = Registry(
    'parameter scheduler', parent=MMENGINE_PARAM_SCHEDULERS, scope=scope)

# 5. 评估与度量 (Metrics & Evaluators)
METRICS = Registry('metric', parent=MMENGINE_METRICS, scope=scope)
EVALUATOR = Registry('evaluator', parent=MMENGINE_EVALUATOR, scope=scope)

# 6. 任务工具 (Task Utils)
TASK_UTILS = Registry('task util', parent=MMENGINE_TASK_UTILS, scope=scope)

# 7. 可视化 (Visualization)
# 【重点】这就是您之前报错缺少的注册器
VISUALIZERS = Registry(
    'visualizer', parent=MMENGINE_VISUALIZERS, scope=scope)
VISBACKENDS = Registry('vis_backend', parent=MMENGINE_VISBACKENDS, scope=scope)

# 8. 数据结构 (Structures)
# 之前的 RotatedBoxes 报错也与此有关
STRUCTURES = Registry('structure', scope=scope)
