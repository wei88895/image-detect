import argparse
import json
import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(__file__), '..')))

from mmengine.config import Config, DictAction
from mmengine.runner import Runner

from mmrotate.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train/test the HRSC2016 baseline and save metrics JSON.')
    parser.add_argument('config', help='Baseline config path.')
    parser.add_argument(
        '--work-dir',
        help='Override work dir. Defaults to work_dirs/<config_name>.')
    parser.add_argument(
        '--checkpoint',
        help='Checkpoint used for evaluation or as initialization.')
    parser.add_argument(
        '--train',
        action='store_true',
        help='Run training before evaluation.')
    parser.add_argument(
        '--skip-test', action='store_true', help='Skip evaluation.')
    parser.add_argument(
        '--out',
        default=None,
        help='Output JSON path. Defaults to <work_dir>/metrics_baseline.json.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='Override settings in the config.')
    return parser.parse_args()


def to_serializable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if hasattr(obj, 'item'):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def build_runner(cfg: Config) -> Runner:
    if 'runner_type' not in cfg:
        return Runner.from_cfg(cfg)
    raise NotImplementedError('Custom runner_type is not supported here.')


def resolve_work_dir(cfg: Config, cli_work_dir: Optional[str]) -> str:
    if cli_work_dir:
        return cli_work_dir
    if cfg.get('work_dir', None):
        return cfg.work_dir
    return osp.join('work_dirs', Path(cfg.filename).stem)


def resolve_checkpoint(work_dir: str, explicit_ckpt: Optional[str]) -> Optional[str]:
    if explicit_ckpt:
        return explicit_ckpt

    last_checkpoint = Path(work_dir) / 'last_checkpoint'
    if last_checkpoint.is_file():
        ckpt_path = last_checkpoint.read_text().strip()
        if ckpt_path:
            return ckpt_path

    best_candidates = sorted(Path(work_dir).glob('best*.pth'))
    if best_candidates:
        return str(best_candidates[-1])

    epoch_candidates = sorted(Path(work_dir).glob('epoch_*.pth'))
    if epoch_candidates:
        return str(epoch_candidates[-1])
    return None


def infer_ap_per_class(cfg: Config, metrics: Dict[str, Any]) -> Dict[str, float]:
    classes = ()
    dataset_cfg = cfg.get('test_dataloader', {}).get('dataset', {})
    if 'metainfo' in dataset_cfg:
        classes = dataset_cfg['metainfo'].get('classes', ())
    if not classes:
        classes = ('ship', )

    map_value = None
    for key, value in metrics.items():
        if str(key).endswith('/mAP'):
            map_value = float(value)
            break
    if map_value is None:
        return {}
    if len(classes) == 1:
        return {str(classes[0]): map_value}
    return {}


def main():
    register_all_modules()
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    cfg.launcher = 'none'
    cfg.work_dir = resolve_work_dir(cfg, args.work_dir)
    os.makedirs(cfg.work_dir, exist_ok=True)

    init_ckpt = args.checkpoint
    if args.train and init_ckpt:
        cfg.load_from = init_ckpt

    if args.train:
        train_runner = build_runner(cfg)
        train_runner.train()

    metrics = {}
    eval_ckpt = resolve_checkpoint(cfg.work_dir, args.checkpoint)
    if not args.skip_test:
        if not eval_ckpt:
            raise FileNotFoundError(
                'No checkpoint found. Pass --checkpoint or run with --train.')
        eval_cfg = Config.fromfile(args.config)
        if args.cfg_options is not None:
            eval_cfg.merge_from_dict(args.cfg_options)
        eval_cfg.launcher = 'none'
        eval_cfg.work_dir = cfg.work_dir
        eval_cfg.load_from = eval_ckpt
        eval_runner = build_runner(eval_cfg)
        metrics = eval_runner.test()

    output = dict(
        config=osp.abspath(args.config),
        work_dir=osp.abspath(cfg.work_dir),
        checkpoint=osp.abspath(eval_ckpt) if eval_ckpt else None,
        metrics=to_serializable(metrics),
        ap_per_class=to_serializable(infer_ap_per_class(cfg, metrics)))
    out_path = args.out or osp.join(cfg.work_dir, 'metrics_baseline.json')
    with open(out_path, 'w', encoding='utf-8') as file:
        json.dump(output, file, indent=2)
    print(json.dumps(output, indent=2))
    print(f'Saved baseline metrics to {out_path}')


if __name__ == '__main__':
    main()
