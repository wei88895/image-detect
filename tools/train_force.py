import argparse
import logging
import os
import os.path as osp
from mmengine.config import Config, DictAction
from mmengine.logging import print_log
from mmengine.runner import Runner
from mmrotate.utils import register_all_modules

# ==============================================================================
# 🛡️ 终极修正版：强制类别映射 (Class Force Mapping)
# ==============================================================================
print("🛡️ 正在执行【全链路】强制注册 (模型+数据+工具+评估)...")

try:
    # 1. 引入根注册表
    import mmrotate.registry
    import mmdet.registry 
    from mmengine.registry import MODELS as ROOT_MODELS
    from mmengine.registry import VISUALIZERS as ROOT_VISUALIZERS
    from mmengine.registry import TASK_UTILS as ROOT_TASK_UTILS
    from mmengine.registry import DATASETS as ROOT_DATASETS
    from mmengine.registry import TRANSFORMS as ROOT_TRANSFORMS
    from mmengine.registry import METRICS as ROOT_METRICS
    
    # 2. 引入具体的类
    
    # --- Models ---
    from mmrotate.models.detectors.rotated_retinanet import RotatedRetinaNet
    from mmrotate.models.dense_heads.aqe_head import AQEHead
    from mmrotate.models.dense_heads.rotated_retina_head import RotatedRetinaHead
    
    # --- Task Utils ---
    try:
        from mmrotate.models.task_modules.coders.delta_xywha_rbbox_coder import DeltaXYWHAOBBoxCoder
    except ImportError:
        from mmrotate.models.task_modules.coders import DeltaXYWHAOBBoxCoder

    try:
        from mmrotate.models.task_modules.prior_generators.fake_rotated_anchor_generator import FakeRotatedAnchorGenerator
    except ImportError:
        from mmrotate.models.task_modules.prior_generators import FakeRotatedAnchorGenerator

    try:
        from mmrotate.models.task_modules.assigners.iou2d_calculator import RBboxOverlaps2D
    except ImportError:
        from mmrotate.models.task_modules.assigners import RBboxOverlaps2D
        
    # --- Datasets & Transforms ---
    from mmrotate.datasets.dota import DOTADataset
    from mmrotate.datasets.transforms import ConvertBoxType

    # --- Metrics ---
    try:
        from mmrotate.evaluation.metrics import DOTAMetric
    except ImportError:
        from mmrotate.evaluation.metrics.dota_metric import DOTAMetric

    # --- Visualizers ---
    from mmrotate.visualization.local_visualizer import RotLocalVisualizer
    
    # 3. 【暴力注册】统统注册到 ROOT (mmengine) 下
    
    # Models
    ROOT_MODELS.register_module(name='RotatedRetinaNet', module=RotatedRetinaNet, force=True)
    ROOT_MODELS.register_module(name='AQEHead', module=AQEHead, force=True)
    ROOT_MODELS.register_module(name='RotatedRetinaHead', module=RotatedRetinaHead, force=True)
    
    # Task Utils
    ROOT_TASK_UTILS.register_module(name='DeltaXYWHAOBBoxCoder', module=DeltaXYWHAOBBoxCoder, force=True)
    ROOT_TASK_UTILS.register_module(name='FakeRotatedAnchorGenerator', module=FakeRotatedAnchorGenerator, force=True)
    ROOT_TASK_UTILS.register_module(name='RBboxOverlaps2D', module=RBboxOverlaps2D, force=True)
    
    # Datasets & Transforms
    ROOT_DATASETS.register_module(name='DOTADataset', module=DOTADataset, force=True)
    ROOT_TRANSFORMS.register_module(name='ConvertBoxType', module=ConvertBoxType, force=True)
    
    # Metrics
    ROOT_METRICS.register_module(name='DOTAMetric', module=DOTAMetric, force=True)

    # Visualizers
    ROOT_VISUALIZERS.register_module(name='RotLocalVisualizer', module=RotLocalVisualizer, force=True)
    
    print(f"  ✅ [ROOT注册] Models 完成")
    print(f"  ✅ [ROOT注册] Utils/Datasets 完成")
    print(f"  ✅ [ROOT注册] Metric (DOTAMetric) 完成")

except ImportError as e:
    print(f"\n❌ 导入失败 (可能是文件路径不对): {e}")
    import traceback
    traceback.print_exc()
    exit(1)
except Exception as e:
    print(f"\n❌ 注册过程发生未知错误: {e}")
    exit(1)
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument('--resume', action='store_true', help='resume from the latest checkpoint')
    
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config')
        
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'], default='none', help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args

def main():
    args = parse_args()

    # 1. 加载 Config
    cfg = Config.fromfile(args.config)
    
    # 2. 保持 default_scope 为 None
    cfg.default_scope = None 
    
    cfg.launcher = args.launcher
    
    # --------------------------------------------------------------------------
    # 🔥 【关键修复】强制指定 HRSC 的类别为 ('ship',)
    # --------------------------------------------------------------------------
    # 定义 HRSC 的类别元组
    hrsc_classes = ('ship',)
    
    # 1. 强制修改模型类别数 (不用再在命令行敲 --cfg-options 了)
    if 'bbox_head' in cfg.model:
        cfg.model.bbox_head.num_classes = 1
    
    # 2. 强制修改 Dataset 的 metainfo，让它只认 'ship'
    # 针对 Train / Val / Test 三个加载器都修改
    for dataloader_name in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        if dataloader_name in cfg:
            # 确保 dataset 配置里有 metainfo
            if 'metainfo' not in cfg[dataloader_name].dataset:
                cfg[dataloader_name].dataset.metainfo = {}
            # 设置类别
            cfg[dataloader_name].dataset.metainfo['classes'] = hrsc_classes
            print(f"  ⚓ [Config修正] {dataloader_name}: 强制类别设为 {hrsc_classes}")

    # 3. 强制修改 Evaluator (如果有的话) 避免评估时还在找飞机
    if 'val_evaluator' in cfg:
        # 有些 metric 支持直接传 classes，有些不用，这里主要靠 dataset 的 metainfo 传递
        pass 
    # --------------------------------------------------------------------------
    
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
        
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs', osp.splitext(osp.basename(args.config))[0])

    if args.resume:
        cfg.resume = True

    # 3. 构建 Runner
    print("🚀 开始构建 Runner...")
    runner = Runner.from_cfg(cfg)
    
    # 4. 启动
    print("🔥 开始训练...")
    runner.train()

if __name__ == '__main__':
    main()