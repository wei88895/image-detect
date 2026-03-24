import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = REPO_ROOT / 'tools' / 'train.py'
EXPORT_SCRIPT = REPO_ROOT / 'tools' / 'analysis_tools' / 'export_redet_experiment.py'

EXPERIMENTS: Dict[str, str] = {
    'redet_plain_probe0': 'configs/redet/redet_plain_probe0.py',
    'redet_plain_probe1': 'configs/redet/redet_plain_probe1.py',
    'redet_decouple_probe0': 'configs/redet/redet_decouple_probe0.py',
    'redet_decouple_probe1': 'configs/redet/redet_decouple_probe1.py',
    'redet_decoupled_probe0': 'configs/redet/redet_decoupled_probe0.py',
    'redet_decoupled_probe1': 'configs/redet/redet_decoupled_probe1.py',
    'redet_decouple_kd_probe0': 'configs/redet/redet_decouple_kd_probe0.py',
    'redet_decouple_kd_probe1': 'configs/redet/redet_decouple_kd_probe1.py',
    'redet_decoupled_kd_probe0': 'configs/redet/redet_decoupled_kd_probe0.py',
    'redet_decoupled_kd_probe1': 'configs/redet/redet_decoupled_kd_probe1.py',
    'redet_decouple_re_probe0': 'configs/redet/redet_decouple_re_probe0.py',
    'redet_decouple_re_probe1': 'configs/redet/redet_decouple_re_probe1.py',
    'redet_decoupled_re_probe0': 'configs/redet/redet_decoupled_re_probe0.py',
    'redet_decoupled_re_probe1': 'configs/redet/redet_decoupled_re_probe1.py',
    'redet_decouple_kdre_probe0': 'configs/redet/redet_decouple_kdre_probe0.py',
    'redet_decouple_kdre_probe1': 'configs/redet/redet_decouple_kdre_probe1.py',
    'redet_decoupled_kdre_probe0': 'configs/redet/redet_decoupled_kdre_probe0.py',
    'redet_decoupled_kdre_probe1': 'configs/redet/redet_decoupled_kdre_probe1.py',
    'redet_decouple_kdre_probe1_stop25':
    'configs/redet/redet_decouple_kdre_probe1_stop25.py',
    'redet_decoupled_kdre_probe1_stop25':
    'configs/redet/redet_decoupled_kdre_probe1_stop25.py',
    'redet_decouple_kdre_probe1_gateoff':
    'configs/redet/redet_decouple_kdre_probe1_gateoff.py',
    'redet_decoupled_kdre_probe1_gateoff':
    'configs/redet/redet_decoupled_kdre_probe1_gateoff.py',
    'redet_decouple_kdre_probe1_gatesimple':
    'configs/redet/redet_decouple_kdre_probe1_gatesimple.py',
    'redet_decoupled_kdre_probe1_gatesimple':
    'configs/redet/redet_decoupled_kdre_probe1_gatesimple.py',
}

GROUPS: Dict[str, List[str]] = {
    'main': [
        'redet_plain_probe0',
        'redet_plain_probe1',
        'redet_decoupled_probe0',
        'redet_decoupled_probe1',
        'redet_decoupled_kd_probe0',
        'redet_decoupled_kd_probe1',
        'redet_decoupled_re_probe0',
        'redet_decoupled_re_probe1',
        'redet_decoupled_kdre_probe0',
        'redet_decoupled_kdre_probe1',
    ],
    'probe0': [name for name in EXPERIMENTS if name.endswith('probe0')],
    'probe1': [name for name in EXPERIMENTS if name.endswith('probe1')],
    'gate': [
        'redet_decoupled_kdre_probe1',
        'redet_decoupled_kdre_probe1_gateoff',
        'redet_decoupled_kdre_probe1_gatesimple',
    ],
    'strategy': [
        'redet_decoupled_kdre_probe1',
        'redet_decoupled_kdre_probe1_stop25',
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Launch ReDet ablation experiments with minimal CLI wrapping.')
    parser.add_argument(
        '--group',
        default='main',
        choices=sorted(GROUPS.keys()),
        help='Predefined experiment group to run.')
    parser.add_argument(
        '--experiments',
        nargs='*',
        default=None,
        help='Explicit experiment names. Overrides --group.')
    parser.add_argument(
        '--work-root',
        default=None,
        help='Optional root directory. Each run becomes <work-root>/<experiment>.')
    parser.add_argument('--seed', type=int, default=None, help='Optional training seed.')
    parser.add_argument(
        '--kd-start', type=int, default=None, help='Override model.kd_cfg.start_epoch.')
    parser.add_argument(
        '--kd-stop', type=int, default=None, help='Override model.kd_cfg.stop_epoch.')
    parser.add_argument(
        '--re-start', type=int, default=None, help='Override model.re_consistency_cfg.start_epoch.')
    parser.add_argument(
        '--re-stop', type=int, default=None, help='Override model.re_consistency_cfg.stop_epoch.')
    parser.add_argument(
        '--shared-start',
        type=int,
        default=None,
        help='Override both KD and RE start epochs.')
    parser.add_argument(
        '--shared-stop',
        type=int,
        default=None,
        help='Override both KD and RE stop epochs, e.g. stop25.')
    parser.add_argument(
        '--gate-mode',
        choices=['off', 'gaussian', 'simple'],
        default=None,
        help='Override ratio gate mode.')
    parser.add_argument(
        '--export-only',
        action='store_true',
        help='Skip training and only export structured results.')
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Benchmark after export and write speed.json.')
    parser.add_argument(
        '--benchmark-mode',
        default='end_to_end',
        choices=['end_to_end', 'model_only', 'both'],
        help='Benchmark mode passed to export_redet_experiment.py.')
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print commands without executing them.')
    return parser.parse_args()


def resolve_experiments(args) -> List[str]:
    if args.experiments:
        return args.experiments
    return GROUPS[args.group]


def build_run_name(base_name: str, args) -> str:
    tokens: List[str] = []
    if args.shared_start is not None:
        tokens.append(f'start{args.shared_start}')
    else:
        if args.kd_start is not None:
            tokens.append(f'kdstart{args.kd_start}')
        if args.re_start is not None:
            tokens.append(f'restart{args.re_start}')
    if args.shared_stop is not None:
        tokens.append(f'stop{args.shared_stop}')
    else:
        if args.kd_stop is not None:
            tokens.append(f'kdstop{args.kd_stop}')
        if args.re_stop is not None:
            tokens.append(f'restop{args.re_stop}')
    if args.gate_mode is not None:
        tokens.append(f'gate{args.gate_mode}')
    if not tokens:
        return base_name
    return f"{base_name}_{'_'.join(tokens)}"


def build_cfg_options(args) -> List[str]:
    cfg_options: List[str] = []
    kd_start = args.shared_start if args.shared_start is not None else args.kd_start
    kd_stop = args.shared_stop if args.shared_stop is not None else args.kd_stop
    re_start = args.shared_start if args.shared_start is not None else args.re_start
    re_stop = args.shared_stop if args.shared_stop is not None else args.re_stop

    if kd_start is not None:
        cfg_options.append(f'model.kd_cfg.start_epoch={kd_start}')
    if kd_stop is not None:
        cfg_options.append(f'model.kd_cfg.stop_epoch={kd_stop}')
    if re_start is not None:
        cfg_options.append(f'model.re_consistency_cfg.start_epoch={re_start}')
    if re_stop is not None:
        cfg_options.append(f'model.re_consistency_cfg.stop_epoch={re_stop}')
    if args.gate_mode is not None:
        cfg_options.append(f'model.ratio_gate_mode={args.gate_mode}')
        cfg_options.append(f'experiment_meta.ratio_gate_mode={args.gate_mode}')
    return cfg_options


def main():
    args = parse_args()
    experiment_names = resolve_experiments(args)
    cfg_options = build_cfg_options(args)

    for experiment_name in experiment_names:
        if experiment_name not in EXPERIMENTS:
            raise KeyError(f'Unknown experiment: {experiment_name}')

        run_name = build_run_name(experiment_name, args)
        config_path = str(REPO_ROOT / EXPERIMENTS[experiment_name])
        work_root = Path(args.work_root) if args.work_root is not None else \
            (REPO_ROOT / 'work_dirs')
        work_dir = str(work_root / run_name)

        run_cfg_options = list(cfg_options)
        run_cfg_options.extend([
            f'experiment_name={run_name}',
            f'experiment_meta.experiment_name={run_name}',
            f'experiment_meta.method_name={run_name}',
        ])

        commands: List[List[str]] = []
        if not args.export_only:
            train_cmd = [sys.executable, str(TRAIN_SCRIPT), config_path]
            train_cmd.extend(['--work-dir', work_dir])
            if args.seed is not None:
                train_cmd.extend(['--seed', str(args.seed)])
            if run_cfg_options:
                train_cmd.extend(['--cfg-options', *run_cfg_options])
            commands.append(train_cmd)

        export_cmd = [
            sys.executable, str(EXPORT_SCRIPT), '--work-dir', work_dir
        ]
        if args.benchmark:
            export_cmd.extend(['--benchmark', '--benchmark-mode', args.benchmark_mode])
        commands.append(export_cmd)

        for command in commands:
            print(' '.join(command))
            if not args.dry_run:
                subprocess.run(command, check=True, cwd=str(REPO_ROOT))


if __name__ == '__main__':
    main()
