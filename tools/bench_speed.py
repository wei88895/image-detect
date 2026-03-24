import argparse
import copy
import os
import os.path as osp
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
from mmengine.config import Config, DictAction
from mmengine.dataset import pseudo_collate
from mmengine.fileio import dump
from mmengine.runner import Runner

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mmrotate.registry import DATASETS
from mmrotate.utils import register_all_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Benchmark HRSC inference speed')
    parser.add_argument('config', help='config file')
    parser.add_argument('checkpoint', help='checkpoint path')
    parser.add_argument('--data-root', help='override data_root for all dataloaders')
    parser.add_argument('--work-dir', help='output directory for speed.json')
    parser.add_argument('--count', type=int, default=200, help='number of samples')
    parser.add_argument('--warmup', type=int, default=20, help='warmup samples')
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


def sample_indices(length: int, count: int) -> list[int]:
    if length <= 0:
        return []
    count = min(length, max(count, 1))
    return np.linspace(0, length - 1, num=count, dtype=int).tolist()


def run_single_sample(model: torch.nn.Module, dataset, index: int):
    data = pseudo_collate([copy.deepcopy(dataset[index])])
    with torch.no_grad():
        return model.test_step(data)[0]


def benchmark_speed(model: torch.nn.Module, dataset, count: int,
                    warmup: int) -> Dict[str, Any]:
    indices = sample_indices(len(dataset), count)
    warmup = min(max(warmup, 0), len(indices))
    measured = indices[warmup:] if warmup < len(indices) else indices

    for idx in indices[:warmup]:
        _ = run_single_sample(model, dataset, idx)

    latencies_ms = []
    for idx in measured:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        _ = run_single_sample(model, dataset, idx)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    if not latencies_ms:
        latencies_ms = [0.0]

    latency = np.array(latencies_ms, dtype=np.float64)
    avg_latency_ms = float(latency.mean())
    fps = float(1000.0 / avg_latency_ms) if avg_latency_ms > 0 else 0.0
    return dict(
        num_samples=len(measured),
        warmup=warmup,
        avg_latency_ms=avg_latency_ms,
        std_latency_ms=float(latency.std()),
        fps=fps)


def main() -> None:
    args = parse_args()
    register_all_modules(init_default_scope=True)

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    if args.data_root:
        override_data_root(cfg, args.data_root)
    cfg.load_from = args.checkpoint
    cfg.launcher = 'none'
    cfg.work_dir = args.work_dir or cfg.get(
        'work_dir', osp.join('./work_dirs',
                             osp.splitext(osp.basename(args.config))[0]))
    os.makedirs(cfg.work_dir, exist_ok=True)

    runner = Runner.from_cfg(cfg)
    dataset = DATASETS.build(copy.deepcopy(cfg.test_dataloader.dataset))
    payload = dict(
        config=args.config,
        checkpoint=args.checkpoint,
        data_root=args.data_root,
        benchmark=benchmark_speed(runner.model, dataset, args.count,
                                  args.warmup))
    out_path = osp.join(cfg.work_dir, 'speed.json')
    dump(payload, out_path)
    print(f'Speed saved to {out_path}')


if __name__ == '__main__':
    main()
