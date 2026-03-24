import argparse
import copy
import json
import os
import os.path as osp
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.runner import Runner

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(__file__), '..', '..')))

from mmrotate.analysis import export_experiment_artifacts
from mmrotate.registry import DATASETS
from mmrotate.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser(
        description='Export structured metrics/meta files for one ReDet experiment.')
    parser.add_argument(
        '--work-dir', required=True, help='Training work_dir to export.')
    parser.add_argument(
        '--config',
        default=None,
        help='Optional config path. Defaults to the copied config inside work_dir.')
    parser.add_argument(
        '--checkpoint',
        default=None,
        help='Checkpoint used for optional speed benchmark.')
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Benchmark FPS/latency on the test split and write speed.json.')
    parser.add_argument(
        '--speed-count', type=int, default=200, help='Number of images to benchmark.')
    parser.add_argument(
        '--warmup', type=int, default=20, help='Warmup images before timing.')
    parser.add_argument(
        '--benchmark-mode',
        default='end_to_end',
        choices=['end_to_end', 'model_only', 'both'],
        help=('Benchmark mode. end_to_end keeps the historical dataset+pipeline+'
              'test_step timing; model_only excludes dataset[index] and collation; '
              'both writes both views while keeping top-level fps/latency backward '
              'compatible.'))
    return parser.parse_args()


def build_runner(cfg: Config) -> Runner:
    if 'runner_type' not in cfg:
        return Runner.from_cfg(cfg)
    raise NotImplementedError('Custom runner_type is not supported here.')


def resolve_config(work_dir: Path, config_path: Optional[str]) -> Config:
    if config_path is None:
        config_candidates = [path for path in work_dir.glob('*.py')
                             if path.name != '__init__.py']
        if not config_candidates:
            raise FileNotFoundError(
                f'No config file found under {work_dir}. Pass --config explicitly.')
        config_path = str(sorted(config_candidates)[-1])
    cfg = Config.fromfile(config_path)
    cfg.launcher = 'none'
    cfg.work_dir = str(work_dir)
    return cfg


def resolve_checkpoint(work_dir: Path, explicit_ckpt: Optional[str]) -> Optional[str]:
    if explicit_ckpt:
        return explicit_ckpt

    last_checkpoint = work_dir / 'last_checkpoint'
    if last_checkpoint.is_file():
        ckpt_path = last_checkpoint.read_text(encoding='utf-8').strip()
        if ckpt_path:
            return ckpt_path

    best_candidates = sorted(work_dir.glob('best*.pth'))
    if best_candidates:
        return str(best_candidates[-1])

    epoch_candidates = sorted(
        work_dir.glob('epoch_*.pth'),
        key=lambda path: int(path.stem.split('_')[-1]))
    if epoch_candidates:
        return str(epoch_candidates[-1])
    return None


def sample_indices(length: int, count: int) -> Sequence[int]:
    if length <= 0:
        return []
    count = min(length, max(count, 1))
    return np.linspace(0, length - 1, num=count, dtype=int).tolist()


def run_single_sample(model: torch.nn.Module, dataset, index: int):
    batch = pseudo_collate([dataset[index]])
    with torch.no_grad():
        return model.test_step(batch)[0]


def run_single_batch(model: torch.nn.Module, batch):
    with torch.no_grad():
        return model.test_step(batch)[0]


def build_cached_batches(dataset, indices: Sequence[int]):
    return [pseudo_collate([dataset[idx]]) for idx in indices]


def _build_benchmark_warnings(total: int,
                              warmup: int,
                              mode: str) -> Sequence[str]:
    warnings = []
    if total < 20:
        warnings.append(
            f'{mode}: speed_count={total} is a smoke-sized sample; '
            'use >=20 images for reportable timing.')
    effective_warmup = min(warmup, total)
    if effective_warmup < 5:
        warnings.append(
            f'{mode}: warmup={effective_warmup} is very small; '
            'use >=5 warmup images to reduce startup bias.')
    if total > 0 and warmup >= total:
        warnings.append(
            f'{mode}: warmup={warmup} >= speed_count={total}; warmup and '
            'timed passes reuse the same items, so treat this as smoke timing only.')
    elif total - effective_warmup < 10:
        warnings.append(
            f'{mode}: only {total - effective_warmup} timed images remain after '
            'warmup; treat this as smoke timing only.')
    return warnings


def _benchmark_from_callable(model: torch.nn.Module,
                             items,
                             warmup: int,
                             runner_fn) -> Dict[str, Any]:
    model.eval()
    use_cuda = torch.cuda.is_available()
    warmup = min(warmup, len(items))
    measured_items = items[warmup:] if warmup < len(items) else items

    for item in items[:warmup]:
        _ = runner_fn(model, item)

    latencies_ms = []
    for item in measured_items:
        if use_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        _ = runner_fn(model, item)
        if use_cuda:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    if not latencies_ms:
        latencies_ms = [0.0]

    latency_array = np.array(latencies_ms, dtype=np.float64)
    avg_latency = float(latency_array.mean())
    fps = float(1000.0 / avg_latency) if avg_latency > 0 else 0.0
    return dict(
        num_samples=len(measured_items),
        warmup=warmup,
        avg_latency_ms=avg_latency,
        std_latency_ms=float(latency_array.std()),
        fps=fps)


def benchmark_end_to_end(runner: Runner, dataset, count: int,
                         warmup: int) -> Dict[str, Any]:
    total = min(len(dataset), max(count, 1))
    indices = sample_indices(len(dataset), total)
    payload = _benchmark_from_callable(
        runner.model, indices, warmup,
        lambda model, index: run_single_sample(model, dataset, index))
    payload['mode'] = 'end_to_end'
    payload['timed_components'] = [
        'dataset[index]',
        'pseudo_collate',
        'model.test_step',
    ]
    warnings = _build_benchmark_warnings(total, warmup, 'end_to_end')
    if warnings:
        payload['warnings'] = warnings
    return payload


def benchmark_model_only(runner: Runner, dataset, count: int,
                         warmup: int) -> Dict[str, Any]:
    total = min(len(dataset), max(count, 1))
    indices = sample_indices(len(dataset), total)
    batches = build_cached_batches(dataset, indices)
    payload = _benchmark_from_callable(
        runner.model, batches, warmup, run_single_batch)
    payload['mode'] = 'model_only'
    payload['timed_components'] = [
        'model.test_step',
    ]
    payload['excluded_components'] = [
        'dataset[index]',
        'pseudo_collate',
    ]
    warnings = _build_benchmark_warnings(total, warmup, 'model_only')
    if warnings:
        payload['warnings'] = warnings
    return payload


def benchmark_speed(runner: Runner,
                    dataset,
                    count: int,
                    warmup: int,
                    benchmark_mode: str = 'end_to_end') -> Dict[str, Any]:
    benchmark_mode = str(benchmark_mode).lower()
    if benchmark_mode == 'end_to_end':
        payload = benchmark_end_to_end(runner, dataset, count, warmup)
        payload['benchmark_mode'] = 'end_to_end'
        payload['primary_benchmark_mode'] = 'end_to_end'
        return payload
    if benchmark_mode == 'model_only':
        payload = benchmark_model_only(runner, dataset, count, warmup)
        payload['benchmark_mode'] = 'model_only'
        payload['primary_benchmark_mode'] = 'model_only'
        return payload
    if benchmark_mode != 'both':
        raise ValueError(f'Unsupported benchmark_mode: {benchmark_mode}')

    end_to_end = benchmark_end_to_end(runner, dataset, count, warmup)
    model_only = benchmark_model_only(runner, dataset, count, warmup)
    return dict(
        benchmark_mode='both',
        primary_benchmark_mode='end_to_end',
        end_to_end=end_to_end,
        model_only=model_only,
        avg_latency_ms=end_to_end.get('avg_latency_ms'),
        std_latency_ms=end_to_end.get('std_latency_ms'),
        fps=end_to_end.get('fps'),
        end_to_end_avg_latency_ms=end_to_end.get('avg_latency_ms'),
        end_to_end_std_latency_ms=end_to_end.get('std_latency_ms'),
        end_to_end_fps=end_to_end.get('fps'),
        model_only_avg_latency_ms=model_only.get('avg_latency_ms'),
        model_only_std_latency_ms=model_only.get('std_latency_ms'),
        model_only_fps=model_only.get('fps'),
        warnings=list(end_to_end.get('warnings', [])) +
        list(model_only.get('warnings', [])))


def main():
    register_all_modules()
    args = parse_args()

    work_dir = Path(args.work_dir)
    cfg = resolve_config(work_dir, args.config)

    speed_payload = None
    if args.benchmark:
        ckpt_path = resolve_checkpoint(work_dir, args.checkpoint)
        if ckpt_path is None:
            raise FileNotFoundError(
                f'No checkpoint found under {work_dir}.')
        cfg.load_from = ckpt_path
        runner = build_runner(cfg)
        dataset = DATASETS.build(copy.deepcopy(cfg.test_dataloader.dataset))
        speed_payload = benchmark_speed(
            runner, dataset, args.speed_count, args.warmup,
            benchmark_mode=args.benchmark_mode)
        export_experiment_artifacts(
            work_dir, cfg=cfg, model=runner.model, speed_payload=speed_payload)
    else:
        export_experiment_artifacts(work_dir, cfg=cfg)

    if speed_payload is not None:
        for message in speed_payload.get('warnings', []):
            print(f'[benchmark warning] {message}')
        speed_path = work_dir / 'speed.json'
        speed_path.write_text(
            json.dumps(speed_payload, indent=2),
            encoding='utf-8')

    print(f'Exported experiment artifacts under {work_dir.resolve()}')


if __name__ == '__main__':
    main()
