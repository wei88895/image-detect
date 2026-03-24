import argparse
import copy
import os
import os.path as osp
import sys
from pathlib import Path

import mmcv
import numpy as np
import torch
from mmengine.config import Config, DictAction
from mmengine.dataset import pseudo_collate
from mmengine.fileio import dump
from mmengine.runner import Runner

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mmrotate.registry import DATASETS, VISUALIZERS
from mmrotate.utils import register_all_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Visualize HRSC predictions')
    parser.add_argument('config', help='config file')
    parser.add_argument('checkpoint', help='checkpoint path')
    parser.add_argument('--data-root', help='override data_root for all dataloaders')
    parser.add_argument('--work-dir', help='work dir containing vis/')
    parser.add_argument('--num-images', type=int, default=8, help='number of images')
    parser.add_argument(
        '--score-thr', type=float, default=0.3, help='prediction score threshold')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override settings in the used config')
    return parser.parse_args()


def override_data_root(cfg: Config, data_root: str) -> None:
    for split in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        dataset_cfg = cfg.get(split, {}).get('dataset')
        if isinstance(dataset_cfg, dict):
            dataset_cfg['data_root'] = data_root


def ensure_ann_pipeline(cfg: Config) -> None:

    def _patch_pipeline(dataloader_key: str):
        dataset_cfg = cfg.get(dataloader_key, {}).get('dataset', {})
        pipeline = dataset_cfg.get('pipeline')
        if not isinstance(pipeline, list):
            return
        has_ann = any(
            isinstance(step, dict) and step.get('type') == 'mmdet.LoadAnnotations'
            for step in pipeline)
        if has_ann:
            return
        new_pipeline = []
        for step in pipeline:
            new_pipeline.append(copy.deepcopy(step))
            if isinstance(step,
                          dict) and step.get('type') == 'mmdet.LoadImageFromFile':
                new_pipeline.append(
                    dict(
                        type='mmdet.LoadAnnotations',
                        with_bbox=True,
                        box_type='qbox'))
                new_pipeline.append(
                    dict(
                        type='ConvertBoxType',
                        box_type_mapping=dict(gt_bboxes='rbox')))
        dataset_cfg['pipeline'] = new_pipeline

    _patch_pipeline('val_dataloader')
    _patch_pipeline('test_dataloader')


def sample_indices(length: int, count: int) -> list[int]:
    if length <= 0:
        return []
    count = min(length, max(count, 1))
    return np.linspace(0, length - 1, num=count, dtype=int).tolist()


def build_visualizer(cfg: Config, dataset_meta: dict):
    visualizer_cfg = copy.deepcopy(
        cfg.get('visualizer', dict(type='RotLocalVisualizer')))
    visualizer_cfg['vis_backends'] = []
    visualizer = VISUALIZERS.build(visualizer_cfg)
    visualizer.dataset_meta = dataset_meta
    return visualizer


def run_single_sample(model, dataset, index: int):
    data = pseudo_collate([copy.deepcopy(dataset[index])])
    with torch.no_grad():
        return model.test_step(data)[0]


def main() -> None:
    args = parse_args()
    register_all_modules(init_default_scope=True)

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    if args.data_root:
        override_data_root(cfg, args.data_root)
    ensure_ann_pipeline(cfg)
    cfg.load_from = args.checkpoint
    cfg.launcher = 'none'
    cfg.work_dir = args.work_dir or cfg.get(
        'work_dir', osp.join('./work_dirs',
                             osp.splitext(osp.basename(args.config))[0]))
    vis_dir = osp.join(cfg.work_dir, 'vis')
    os.makedirs(vis_dir, exist_ok=True)

    runner = Runner.from_cfg(cfg)
    dataset = DATASETS.build(copy.deepcopy(cfg.test_dataloader.dataset))
    visualizer = build_visualizer(cfg, getattr(dataset, 'metainfo', {}))

    selected = []
    for vis_idx, data_idx in enumerate(sample_indices(len(dataset),
                                                      args.num_images)):
        pred_sample = run_single_sample(runner.model, dataset, data_idx)
        img_path = pred_sample.metainfo['img_path']
        image = mmcv.imread(img_path, channel_order='rgb')
        out_file = osp.join(vis_dir, f'{vis_idx:02d}_{Path(img_path).stem}.png')
        visualizer.add_datasample(
            name=Path(img_path).stem,
            image=image,
            data_sample=pred_sample,
            draw_gt=True,
            draw_pred=True,
            show=False,
            out_file=out_file,
            pred_score_thr=args.score_thr)
        selected.append(
            dict(index=data_idx, img_path=img_path, out_file=out_file))

    dump(dict(images=selected), osp.join(vis_dir, 'selected_images.json'))
    print(f'Visualizations saved to {vis_dir}')


if __name__ == '__main__':
    main()
