import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from mmengine.config import Config


TRAIN_RE = re.compile(r'Epoch\(train\)\s*\[(\d+)\]\[\s*(\d+)/(\d+)\]')
VAL_RE = re.compile(r'Epoch\(val\)\s*\[(\d+)\]\[\s*(\d+)/(\d+)\]')
MAP_RE = re.compile(r'mAP:\s*([0-9]*\.?[0-9]+)')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run the additive DOTA smoke chain sequentially.')
    parser.add_argument(
        '--configs',
        nargs='*',
        default=None,
        help='Optional explicit config list. Defaults to the 7-step DOTA chain.')
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Optional batch size override for every run.')
    parser.add_argument(
        '--python',
        default=sys.executable,
        help='Python executable used to launch tools/train.py.')
    parser.add_argument(
        '--workdir-root',
        default=None,
        help='Optional root for overriding work_dir via cfg-options.')
    parser.add_argument(
        '--cfg-options',
        nargs='*',
        default=[],
        help='Extra cfg-options passed to every run as key=value pairs.')
    return parser.parse_args()


def _render_bar(progress: float, width: int = 28) -> str:
    progress = min(max(progress, 0.0), 1.0)
    filled = int(progress * width)
    return '[' + ('#' * filled) + ('-' * (width - filled)) + ']'


def _config_max_epochs(config_path: Path) -> int:
    cfg = Config.fromfile(str(config_path))
    train_cfg = cfg.get('train_cfg', {})
    return int(train_cfg.get('max_epochs', 1))


def _experiment_name(config_path: Path) -> str:
    cfg = Config.fromfile(str(config_path))
    return str(cfg.get('experiment_name', config_path.stem))


def _build_cfg_options(args, config_path: Path) -> List[str]:
    cfg_options = list(args.cfg_options)
    if args.batch_size is not None:
        cfg_options.append(f'train_dataloader.batch_size={int(args.batch_size)}')
    if args.workdir_root:
        exp_name = _experiment_name(config_path)
        work_dir = Path(args.workdir_root) / exp_name
        cfg_options.append(f'work_dir={str(work_dir).replace(os.sep, "/")}')
    return cfg_options


def _print_progress(exp_idx: int,
                    total_exp: int,
                    exp_name: str,
                    epoch: int,
                    max_epochs: int,
                    iteration: int,
                    max_iter: int,
                    last_map: Optional[float]) -> None:
    total_steps = max(max_epochs * max_iter, 1)
    current_steps = min((epoch - 1) * max_iter + iteration, total_steps)
    progress = current_steps / total_steps
    map_text = '--' if last_map is None else f'{last_map:.4f}'
    message = (
        f'\r[{exp_idx}/{total_exp}] {exp_name} '
        f'E{epoch:02d}/{max_epochs:02d} '
        f'I{iteration:03d}/{max_iter:03d} '
        f'{_render_bar(progress)} {progress * 100:5.1f}% '
        f'last mAP {map_text}')
    sys.stdout.write(message)
    sys.stdout.flush()


def run_experiment(exp_idx: int, total_exp: int, config_path: Path, args) -> None:
    exp_name = _experiment_name(config_path)
    max_epochs = _config_max_epochs(config_path)
    cfg_options = _build_cfg_options(args, config_path)
    repo_root = Path(__file__).resolve().parents[1]
    raw_log_path = repo_root / 'tmp_downloads' / f'{exp_name}_raw_console.log'
    raw_log_path.parent.mkdir(parents=True, exist_ok=True)

    command = [args.python, '-u', 'tools/train.py', str(config_path)]
    if cfg_options:
        command.extend(['--cfg-options', *cfg_options])

    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'

    print(f'\n[{exp_idx}/{total_exp}] starting {exp_name}')
    process = subprocess.Popen(
        command,
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env)

    last_map = None
    max_iter = 1
    recent_lines: List[str] = []
    with raw_log_path.open('w', encoding='utf-8', errors='replace') as raw_log:
        try:
            for raw_line in process.stdout:
                raw_log.write(raw_line)
                raw_log.flush()

                line = raw_line.rstrip()
                if line:
                    recent_lines.append(line)
                    if len(recent_lines) > 200:
                        recent_lines.pop(0)
                train_match = TRAIN_RE.search(line)
                if train_match:
                    epoch = int(train_match.group(1))
                    iteration = int(train_match.group(2))
                    max_iter = int(train_match.group(3))
                    _print_progress(exp_idx, total_exp, exp_name, epoch,
                                    max_epochs, iteration, max_iter, last_map)
                    continue

                val_match = VAL_RE.search(line)
                if val_match:
                    epoch = int(val_match.group(1))
                    iteration = int(val_match.group(2))
                    max_iter = int(val_match.group(3))
                    _print_progress(exp_idx, total_exp, exp_name, epoch,
                                    max_epochs, iteration, max_iter, last_map)
                    if iteration == max_iter:
                        map_match = MAP_RE.search(line)
                        if map_match:
                            last_map = float(map_match.group(1))
                            sys.stdout.write(
                                f'\n[{exp_idx}/{total_exp}] {exp_name} '
                                f'epoch {epoch} validation mAP {last_map:.4f}\n')
                            sys.stdout.flush()
                    continue

                if 'Saving checkpoint at' in line or 'Epoch(val)' in line or \
                        'best' in line.lower():
                    sys.stdout.write(f'\n{line}\n')
                    sys.stdout.flush()
                    continue

                if 'Traceback' in line or 'Error' in line or 'Exception' in line:
                    sys.stdout.write(f'\n{line}\n')
                    sys.stdout.flush()
        finally:
            return_code = process.wait()
            sys.stdout.write('\n')
            sys.stdout.flush()

    if return_code != 0:
        sys.stdout.write(
            f'[{exp_idx}/{total_exp}] raw tail from {exp_name} before failure:\n')
        for line in recent_lines[-80:]:
            sys.stdout.write(f'{line}\n')
        sys.stdout.flush()
        raise RuntimeError(
            f'Experiment {exp_name} failed with return code {return_code}.')
    print(f'[{exp_idx}/{total_exp}] finished {exp_name}')


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.configs:
        experiments = [Path(path) for path in args.configs]
    else:
        experiments = [
            repo_root / 'configs' / 'redet' /
            'redet_dota_chain_step01_plain_smoke.py',
            repo_root / 'configs' / 'redet' /
            'redet_dota_chain_step02_decoupled_smoke.py',
            repo_root / 'configs' / 'redet' /
            'redet_dota_chain_step03_anchor_release_smoke.py',
            repo_root / 'configs' / 'redet' /
            'redet_dota_chain_step04_anchor_release_kd_smoke.py',
            repo_root / 'configs' / 'redet' /
            'redet_dota_chain_step05_anchor_release_kdre_smoke.py',
            repo_root / 'configs' / 'redet' /
            'redet_dota_chain_step06_anchor_release_kdre_probe_smoke.py',
            repo_root / 'configs' / 'redet' /
            'redet_dota_chain_step07_anchor_release_kdre_probe_coupling_smoke.py',
        ]

    for idx, config_path in enumerate(experiments, start=1):
        run_experiment(idx, len(experiments), config_path, args)


if __name__ == '__main__':
    main()
