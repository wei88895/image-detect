import argparse
import copy
import json
import os
import os.path as osp
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import mmcv
import matplotlib.pyplot as plt
import numpy as np
import torch
from mmengine.config import Config, DictAction
from mmengine.dataset import pseudo_collate
from mmengine.runner import Runner

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(__file__), '..', '..')))

from mmrotate.registry import DATASETS, VISUALIZERS
from mmrotate.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run HRSC2016 baseline/ours evaluation, visualization and speed benchmark.')
    parser.add_argument('--baseline', required=True, help='Baseline config path.')
    parser.add_argument('--ours', required=True, help='Ours config path.')
    parser.add_argument('--baseline-ckpt', default=None, help='Baseline checkpoint.')
    parser.add_argument('--ours-ckpt', default=None, help='Ours checkpoint.')
    parser.add_argument(
        '--out-dir',
        default=None,
        help='Output directory. Defaults to work_dirs/<ours_config_name>/analysis.')
    parser.add_argument(
        '--vis-count', type=int, default=8, help='Number of visualization images.')
    parser.add_argument(
        '--speed-count', type=int, default=200, help='Number of images for speed test.')
    parser.add_argument(
        '--warmup', type=int, default=20, help='Warmup images for speed test.')
    parser.add_argument(
        '--benchmark-mode',
        default='end_to_end',
        choices=['end_to_end', 'model_only', 'both'],
        help='Speed benchmark mode. Defaults to the historical end_to_end timing.')
    parser.add_argument(
        '--pred-score-thr',
        type=float,
        default=0.3,
        help='Visualization score threshold.')
    parser.add_argument(
        '--skip-speed', action='store_true', help='Skip speed benchmark.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='Overrides applied to both configs.')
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


def resolve_work_dir(cfg: Config, fallback_root: str) -> str:
    if cfg.get('work_dir', None):
        return cfg.work_dir
    return osp.join(fallback_root, Path(cfg.filename).stem)


def resolve_checkpoint(cfg: Config, explicit_ckpt: Optional[str]) -> str:
    if explicit_ckpt:
        return explicit_ckpt

    work_dir = cfg.work_dir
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

    raise FileNotFoundError(
        f'No checkpoint found for {cfg.filename}. Pass an explicit checkpoint.')


def infer_ap_per_class(dataset_meta: Dict[str, Any],
                       metrics: Dict[str, Any]) -> Dict[str, float]:
    classes = dataset_meta.get('classes', ('ship', ))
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


def get_map_value(metrics: Dict[str, Any]) -> float:
    for key, value in metrics.items():
        if str(key).endswith('/mAP'):
            return float(value)
    return 0.0


def get_params_m(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def evaluate_config(config_path: str,
                    checkpoint: Optional[str],
                    base_out_dir: str,
                    cfg_options: Optional[Dict[str, Any]]) -> Tuple[Config, Runner, Dict[str, Any], Dict[str, Any]]:
    cfg = Config.fromfile(config_path)
    if cfg_options is not None:
        cfg.merge_from_dict(cfg_options)
    cfg.launcher = 'none'
    cfg.work_dir = resolve_work_dir(cfg, base_out_dir)
    ckpt_path = resolve_checkpoint(cfg, checkpoint)
    cfg.load_from = ckpt_path

    runner = build_runner(cfg)
    metrics = runner.test()
    dataset = DATASETS.build(copy.deepcopy(cfg.test_dataloader.dataset))
    payload = dict(
        config=osp.abspath(config_path),
        checkpoint=osp.abspath(ckpt_path),
        work_dir=osp.abspath(cfg.work_dir),
        metrics=to_serializable(metrics),
        ap_per_class=to_serializable(
            infer_ap_per_class(getattr(dataset, 'metainfo', {}), metrics)),
        params_m=round(get_params_m(runner.model), 3))
    return cfg, runner, dataset, payload


def build_visualizer(cfg: Config, dataset_meta: Dict[str, Any]):
    visualizer_cfg = copy.deepcopy(cfg.get('visualizer', dict(type='RotLocalVisualizer')))
    visualizer_cfg['vis_backends'] = []
    visualizer = VISUALIZERS.build(visualizer_cfg)
    visualizer.dataset_meta = dataset_meta
    return visualizer


def sample_indices(length: int, count: int) -> Sequence[int]:
    if length <= 0:
        return []
    count = min(length, max(count, 1))
    return np.linspace(0, length - 1, num=count, dtype=int).tolist()


def run_single_sample(model: torch.nn.Module, dataset, index: int):
    batch = pseudo_collate([dataset[index]])
    with torch.no_grad():
        output = model.test_step(batch)[0]
    return output


def run_single_batch(model: torch.nn.Module, batch):
    with torch.no_grad():
        output = model.test_step(batch)[0]
    return output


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


def save_visualizations(cfg: Config,
                        runner: Runner,
                        dataset,
                        out_dir: str,
                        count: int,
                        pred_score_thr: float) -> None:
    os.makedirs(out_dir, exist_ok=True)
    visualizer = build_visualizer(cfg, getattr(dataset, 'metainfo', {}))
    indices = sample_indices(len(dataset), count)

    for vis_idx, data_idx in enumerate(indices):
        pred_sample = run_single_sample(runner.model, dataset, data_idx)
        img_path = pred_sample.metainfo['img_path']
        image = mmcv.imread(img_path, channel_order='rgb')
        out_file = osp.join(out_dir, f'{vis_idx:02d}_{Path(img_path).stem}.png')
        visualizer.add_datasample(
            name=Path(img_path).stem,
            image=image,
            data_sample=pred_sample,
            draw_gt=True,
            draw_pred=True,
            show=False,
            out_file=out_file,
            pred_score_thr=pred_score_thr)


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


def benchmark_speed(runner: Runner,
                    dataset,
                    count: int,
                    warmup: int,
                    benchmark_mode: str = 'end_to_end') -> Dict[str, Any]:
    total = min(len(dataset), max(count, 1))
    indices = sample_indices(len(dataset), total)
    benchmark_mode = str(benchmark_mode).lower()
    if benchmark_mode == 'end_to_end':
        payload = _benchmark_from_callable(
            runner.model, indices, warmup,
            lambda model, index: run_single_sample(model, dataset, index))
        payload.update(
            benchmark_mode='end_to_end',
            primary_benchmark_mode='end_to_end',
            timed_components=['dataset[index]', 'pseudo_collate', 'model.test_step'])
        warnings = _build_benchmark_warnings(total, warmup, 'end_to_end')
        if warnings:
            payload['warnings'] = warnings
        return payload
    if benchmark_mode == 'model_only':
        batches = [pseudo_collate([dataset[idx]]) for idx in indices]
        payload = _benchmark_from_callable(
            runner.model, batches, warmup, run_single_batch)
        payload.update(
            benchmark_mode='model_only',
            primary_benchmark_mode='model_only',
            timed_components=['model.test_step'],
            excluded_components=['dataset[index]', 'pseudo_collate'])
        warnings = _build_benchmark_warnings(total, warmup, 'model_only')
        if warnings:
            payload['warnings'] = warnings
        return payload
    if benchmark_mode != 'both':
        raise ValueError(f'Unsupported benchmark_mode: {benchmark_mode}')
    end_to_end = benchmark_speed(
        runner, dataset, count, warmup, benchmark_mode='end_to_end')
    model_only = benchmark_speed(
        runner, dataset, count, warmup, benchmark_mode='model_only')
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


def save_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(to_serializable(payload), file, indent=2)


def plot_map_compare(baseline_payload: Dict[str, Any],
                     ours_payload: Dict[str, Any],
                     out_file: str) -> None:
    os.makedirs(osp.dirname(out_file), exist_ok=True)
    names = ['baseline', 'ours']
    values = [get_map_value(baseline_payload['metrics']),
              get_map_value(ours_payload['metrics'])]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(names, values, color=['#4c78a8', '#f58518'], width=0.55)
    plt.ylabel('mAP')
    plt.ylim(0, max(values + [0.05]) * 1.15)
    plt.title('HRSC2016 mAP Comparison')
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.002,
            f'{value:.4f}',
            ha='center',
            va='bottom')
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close()


def main():
    register_all_modules()
    args = parse_args()

    out_dir = args.out_dir or osp.join(
        'work_dirs', Path(args.ours).stem, 'analysis')
    figures_dir = osp.join(out_dir, 'figures')
    vis_dir = osp.join(out_dir, 'vis')
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    baseline_cfg, baseline_runner, baseline_dataset, baseline_payload = \
        evaluate_config(args.baseline, args.baseline_ckpt, out_dir,
                        args.cfg_options)
    ours_cfg, ours_runner, ours_dataset, ours_payload = evaluate_config(
        args.ours, args.ours_ckpt, out_dir, args.cfg_options)

    save_json(osp.join(out_dir, 'metrics_baseline.json'), baseline_payload)
    save_json(osp.join(out_dir, 'metrics_ours.json'), ours_payload)

    save_visualizations(
        ours_cfg,
        ours_runner,
        ours_dataset,
        vis_dir,
        args.vis_count,
        args.pred_score_thr)
    plot_map_compare(
        baseline_payload,
        ours_payload,
        osp.join(figures_dir, 'map_compare.png'))

    if not args.skip_speed:
        speed_payload = dict(
            baseline=benchmark_speed(
                baseline_runner, baseline_dataset, args.speed_count, args.warmup,
                benchmark_mode=args.benchmark_mode),
            ours=benchmark_speed(
                ours_runner, ours_dataset, args.speed_count, args.warmup,
                benchmark_mode=args.benchmark_mode))
        benchmark_warnings = []
        for variant_name in ('baseline', 'ours'):
            for message in speed_payload[variant_name].get('warnings', []):
                tagged = f'{variant_name}: {message}'
                benchmark_warnings.append(tagged)
                print(f'[benchmark warning] {tagged}')
        if benchmark_warnings:
            speed_payload['warnings'] = benchmark_warnings
        save_json(osp.join(out_dir, 'speed.json'), speed_payload)

    print(f'Outputs saved to {osp.abspath(out_dir)}')


if __name__ == '__main__':
    main()
