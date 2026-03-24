from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List


REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_EXE = Path(sys.executable)
STATUS_PATH = REPO_ROOT / 'output_6' / 're_active_formal_status.json'
LIVE_LOG_PATH = REPO_ROOT / 'output_6' / 're_active_formal_live.log'

EXPERIMENTS = [
    dict(
        name='redet_decoupled_re_probe0_reactive_student',
        config='configs/redet/redet_decoupled_re_probe0_reactive_student.py',
    ),
    dict(
        name='redet_decoupled_kdre_probe0_reactive_student',
        config='configs/redet/redet_decoupled_kdre_probe0_reactive_student.py',
    ),
    dict(
        name='redet_decoupled_re_probe1_reactive_probe',
        config='configs/redet/redet_decoupled_re_probe1_reactive_probe.py',
    ),
]


def write_status(state: str, experiment: str, step: str, completed: int,
                 message: str = '') -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        timestamp=__import__('datetime').datetime.now().isoformat(timespec='seconds'),
        state=state,
        current_experiment=experiment,
        step=step,
        completed_experiments=completed,
        total_experiments=len(EXPERIMENTS),
        python_exe=str(PYTHON_EXE),
        message=message,
    )
    STATUS_PATH.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def log_line(text: str) -> None:
    LIVE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LIVE_LOG_PATH.open('a', encoding='utf-8') as file:
        file.write(text.rstrip() + '\n')


def has_required_artifacts(work_dir: Path) -> bool:
    required = [
        'experiment_meta.json',
        'final_summary.json',
        'metrics_epoch.csv',
        'speed.json',
        'diagnostics_meta.json',
        'gradient_diagnostics.csv',
        'gate_diagnostics.csv',
        'teacher_student_diagnostics.csv',
    ]
    return all((work_dir / name).is_file() for name in required)


def has_resume_checkpoint(work_dir: Path) -> bool:
    last_checkpoint = work_dir / 'last_checkpoint'
    if not last_checkpoint.is_file():
        return False
    checkpoint_path = last_checkpoint.read_text(encoding='utf-8').strip()
    return bool(checkpoint_path) and Path(checkpoint_path).is_file()


def run_step(command: List[str], experiment: str, step: str, completed: int) -> None:
    write_status('running', experiment, step, completed, ' '.join(command))
    log_line(f'[{experiment}::{step}] {" ".join(command)}')
    with LIVE_LOG_PATH.open('a', encoding='utf-8') as logfile:
        process = subprocess.Popen(
            [str(PYTHON_EXE), *command],
            cwd=str(REPO_ROOT),
            stdout=logfile,
            stderr=subprocess.STDOUT,
            text=True,
            env=dict(os.environ),
        )
        return_code = process.wait()
    if return_code != 0:
        write_status('failed', experiment, step, completed, f'exit_code={return_code}')
        raise SystemExit(return_code)


def main() -> None:
    LIVE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not LIVE_LOG_PATH.exists():
        LIVE_LOG_PATH.write_text('', encoding='utf-8')
    else:
        log_line('[queue] resume/restart requested')

    completed = 0
    for experiment in EXPERIMENTS:
        name = experiment['name']
        work_dir = REPO_ROOT / 'work_dirs' / name
        if has_required_artifacts(work_dir):
            log_line(f'[{name}] skip existing complete artifacts')
            completed += 1
            continue
        train_command = [
            'tools/train.py',
            experiment['config'],
            '--work-dir',
            f'work_dirs/{name}',
        ]
        if has_resume_checkpoint(work_dir):
            train_command.extend([
                '--resume',
                '--cfg-options',
                'load_from=None',
            ])
            log_line(f'[{name}] resume from existing checkpoint')
        run_step(train_command, name, 'train', completed)
        run_step([
            'tools/analysis_tools/export_redet_experiment.py',
            '--work-dir',
            f'work_dirs/{name}',
            '--benchmark',
            '--speed-count',
            '200',
            '--warmup',
            '20',
        ], name, 'export+benchmark', completed)
        completed += 1

    rebuild_label = 'summary_rebuild'
    run_step([
        'scripts/analysis/build_plot_dataset.py',
        '--roots',
        'output_1', 'output_2', 'output_3', 'output_4', 'output_5', 'output_6',
        'work_dirs',
        '--out-dir',
        'output_6',
    ], rebuild_label, 'build_plot_dataset', completed)
    run_step([
        'scripts/analysis/render_ablation_table.py',
        '--summary',
        'output_6/plot_ready_summary.csv',
        '--out-dir',
        'output_6/tables',
    ], rebuild_label, 'render_table', completed)
    run_step([
        'scripts/analysis/plot_paper_style.py',
        '--summary',
        'output_6/plot_ready_summary.csv',
        '--out-dir',
        'output_6/paper_report_figures',
        '--formats',
        'png',
        'pdf',
    ], rebuild_label, 'plot_paper_style', completed)
    write_status('completed', '', 'done', completed)


if __name__ == '__main__':
    main()
