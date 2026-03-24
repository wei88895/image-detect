"""Evaluate a checkpoint on HRSC2016 and export detections to JSON.

This is a lightweight wrapper around Runner.test() that:
- forces module registration to avoid scope errors
- optionally overrides dataset roots via --data-root
- dumps raw predictions with DumpResults
- converts predictions to a JSON that also carries fused/quality scores
"""
import argparse
import os
import os.path as osp
import sys
import copy
from typing import List, Optional

from mmengine.config import Config, DictAction
from mmengine.fileio import dump, load
from mmengine.registry import DATASETS, RUNNERS
from mmengine.runner import Runner

# ensure project root on path when called from tools/
ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mmrotate.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser(
        description='Test model and export detections for HRSC2016')
    parser.add_argument('config', help='config file')
    parser.add_argument('checkpoint', help='checkpoint path')
    parser.add_argument(
        '--data-root',
        help='override data_root for train/val/test dataloaders')
    parser.add_argument(
        '--work-dir',
        help='directory to save logs/metrics/detections (default: cfg.work_dir)')
    parser.add_argument(
        '--score-thr',
        type=float,
        default=0.05,
        help='filter detections below this score when exporting json')
    parser.add_argument(
        '--nms-aqe-return-fused',
        action='store_true',
        help='keep fused_scores from AQE head for quality estimation')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    return parser.parse_args()


def override_data_root(cfg: Config, data_root: str) -> None:
    """Update data_root for all dataloaders if provided."""
    for split in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        if split not in cfg:
            continue
        dataset_cfg = cfg[split].get('dataset')
        if isinstance(dataset_cfg, dict):
            dataset_cfg['data_root'] = data_root


def print_dataset_paths(cfg: Config) -> None:
    """Print the resolved dataset roots for train/val/test."""
    print('Resolved HRSC dataset paths:')
    for split in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        dataset_cfg = cfg.get(split, {}).get('dataset', {})
        if not isinstance(dataset_cfg, dict):
            continue
        print(
            f'  {split}: data_root={dataset_cfg.get("data_root")}, '
            f'ann_file={dataset_cfg.get("ann_file")}, '
            f'data_prefix={dataset_cfg.get("data_prefix")}')


def ensure_ann_pipeline(cfg: Config) -> None:
    """Ensure annotation loading exists for val/test pipelines."""

    def _patch_pipeline(dataloader_key: str):
        if dataloader_key not in cfg:
            return
        ds_cfg = cfg[dataloader_key].get('dataset', {})
        pipeline = ds_cfg.get('pipeline', None)
        if not isinstance(pipeline, list):
            return
        has_ann = any(
            step.get('type') == 'mmdet.LoadAnnotations'
            for step in pipeline
            if isinstance(step, dict))
        if has_ann:
            return
        new_pipe = []
        for step in pipeline:
            new_pipe.append(copy.deepcopy(step))
            if step.get('type') == 'mmdet.LoadImageFromFile':
                new_pipe.append(
                    dict(
                        type='mmdet.LoadAnnotations',
                        with_bbox=True,
                        box_type='qbox'))
                new_pipe.append(
                    dict(
                        type='ConvertBoxType',
                        box_type_mapping=dict(gt_bboxes='rbox')))
        ds_cfg['pipeline'] = new_pipe

    _patch_pipeline('val_dataloader')
    _patch_pipeline('test_dataloader')


def build_classes(cfg: Config) -> Optional[List[str]]:
    """Return class names from dataset metainfo if available."""
    if 'test_dataloader' not in cfg:
        return None
    test_dataset = DATASETS.build(cfg.test_dataloader.dataset)
    meta = getattr(test_dataset, 'metainfo', None)
    classes = meta.get('classes') if meta else None
    if isinstance(classes, tuple):
        classes = list(classes)
    return classes


def main():
    args = parse_args()
    os.environ.setdefault('LOCAL_RANK', str(args.local_rank))
    register_all_modules(init_default_scope=True)

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    if args.data_root:
        override_data_root(cfg, args.data_root)
    ensure_ann_pipeline(cfg)
    print_dataset_paths(cfg)

    cfg.launcher = args.launcher
    cfg.load_from = args.checkpoint
    if args.work_dir:
        cfg.work_dir = args.work_dir
    else:
        cfg.work_dir = cfg.get(
            'work_dir',
            osp.join('./work_dirs',
                     osp.splitext(osp.basename(args.config))[0]))
    os.makedirs(cfg.work_dir, exist_ok=True)

    # keep fused_scores for AQE quality extraction
    if args.nms_aqe_return_fused:
        head = cfg.model.get('bbox_head', {})
        head['nms_aqe_return_fused'] = True
        cfg.model['bbox_head'] = head

    # add DumpResults metric
    out_pkl = osp.join(cfg.work_dir, 'results.pkl')
    from mmengine.evaluator import DumpResults
    runner_kwargs = dict(test_evaluator=cfg.get('test_evaluator', None))
    # build runner first to access evaluator
    runner = Runner.from_cfg(cfg) if 'runner_type' not in cfg else RUNNERS.build(
        cfg)
    runner.test_evaluator.metrics.append(DumpResults(out_file_path=out_pkl))

    metrics = runner.test()
    metrics_path = osp.join(cfg.work_dir, 'metrics.json')
    dump(metrics, metrics_path)

    # convert predictions to json
    classes = build_classes(cfg)
    preds = load(out_pkl)
    det_results = []
    xi = None
    try:
        xi = cfg.model.get('bbox_head', {}).get('nms_aqe_xi', None)
    except Exception:
        xi = None

    for data_sample in preds:
        meta = getattr(data_sample, 'metainfo', {}) or {}
        pred = getattr(data_sample, 'pred_instances', None)
        if pred is None and isinstance(data_sample, dict):
            pred = data_sample.get('pred_instances', None)
            if not meta:
                meta = {k: v for k, v in data_sample.items() if k != 'pred_instances'}

        if pred is None:
            continue

        if isinstance(pred, dict):
            bboxes = pred.get('bboxes', None)
            scores = pred.get('scores', None)
            labels = pred.get('labels', None)
            fused = pred.get('fused_scores', pred.get('nms_scores', None))
        else:
            bboxes = getattr(pred, 'bboxes', None)
            scores = getattr(pred, 'scores', None)
            labels = getattr(pred, 'labels', None)
            fused = getattr(pred, 'fused_scores',
                            getattr(pred, 'nms_scores', None))

        if bboxes is None or scores is None or labels is None:
            continue

        img_path = meta.get('img_path') or meta.get('img_filename') or ''
        img_name = osp.basename(img_path) if img_path else str(
            meta.get('img_id', ''))

        records = []
        for i in range(len(bboxes)):
            score = float(scores[i])
            if score < args.score_thr:
                continue
            record = {
                'bbox': [float(x) for x in bboxes[i].tolist()],
                'score': score,
                'label': int(labels[i])
            }
            if classes:
                record['label_name'] = classes[int(labels[i])]
            if fused is not None:
                fused_score = float(fused[i])
                record['fused_score'] = fused_score
                if xi:
                    quality = max(0.0, (fused_score - score) / float(xi))
                    record['quality'] = quality
            records.append(record)

        det_results.append(
            dict(
                img_id=meta.get('img_id', None),
                img_name=img_name,
                img_path=img_path,
                preds=records))

    det_json = dict(
        config=args.config,
        checkpoint=args.checkpoint,
        data_root=args.data_root,
        classes=classes,
        score_thr=args.score_thr,
        results=det_results,
        metrics=metrics)
    det_json_path = osp.join(cfg.work_dir, 'dets.json')
    legacy_det_json_path = osp.join(cfg.work_dir, 'detections.json')
    dump(det_json, det_json_path)
    dump(det_json, legacy_det_json_path)

    print(f'Metrics saved to {metrics_path}')
    print(f'Detections saved to {det_json_path}')
    print(f'Legacy detections saved to {legacy_det_json_path}')
    print(f'Raw results saved to {out_pkl}')


if __name__ == '__main__':
    main()
