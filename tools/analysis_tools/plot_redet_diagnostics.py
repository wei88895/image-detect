from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Plot optional diagnostics exported by ReDet diagnostics hook.')
    parser.add_argument('--work-dir', required=True, help='Experiment work_dir')
    parser.add_argument(
        '--out-dir',
        default=None,
        help='Output directory. Defaults to <work-dir>/diagnostics_figures')
    parser.add_argument(
        '--formats',
        nargs='+',
        default=['png', 'pdf'],
        choices=['png', 'pdf'],
        help='Figure formats to save.')
    return parser.parse_args()


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open('r', encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def parse_float(value: Any) -> Optional[float]:
    if value in (None, '', 'NA'):
        return None
    try:
        return float(value)
    except Exception:
        return None


def parse_int(value: Any) -> Optional[int]:
    if value in (None, '', 'NA'):
        return None
    try:
        return int(float(value))
    except Exception:
        return None


def parse_bool(value: Any) -> Optional[bool]:
    if value in (True, 'True', 'true', '1', 1):
        return True
    if value in (False, 'False', 'false', '0', 0):
        return False
    return None


def init_matplotlib():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'figure.dpi': 180,
        'savefig.dpi': 320,
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'legend.fontsize': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.18,
        'grid.linestyle': '--',
    })
    return plt


def save(fig, out_dir: Path, stem: str, formats: List[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(out_dir / f'{stem}.{fmt}', bbox_inches='tight')


def x_values(rows: List[Dict[str, Any]]) -> List[int]:
    xs = []
    for row in rows:
        xs.append(parse_int(row.get('global_iter')) or parse_int(row.get('iter')) or 0)
    return xs


def y_values(rows: List[Dict[str, Any]], key: str) -> List[float]:
    values = []
    for row in rows:
        value = parse_float(row.get(key))
        values.append(float('nan') if value is None else value)
    return values


def y_bool_values(rows: List[Dict[str, Any]], key: str) -> List[float]:
    values = []
    for row in rows:
        value = parse_bool(row.get(key))
        values.append(float('nan') if value is None else float(value))
    return values


def has_any_value(rows: List[Dict[str, Any]], key: str) -> bool:
    return any(parse_float(row.get(key)) is not None for row in rows)


def missing_columns(rows: List[Dict[str, Any]], expected: List[str]) -> List[str]:
    if not rows:
        return expected
    available = set(rows[0].keys())
    return [key for key in expected if key not in available]


def write_warnings(path: Path, messages: List[str]) -> None:
    if not messages:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(messages) + '\n', encoding='utf-8')


def plot_gradient(plt, rows: List[Dict[str, Any]], out_dir: Path,
                  formats: List[str]) -> bool:
    if not rows:
        return False
    xs = x_values(rows)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9.0), sharex=True,
                             constrained_layout=True)
    axes[0].plot(xs, y_values(rows, 'g_sup_norm'), label='||g_sup||', linewidth=2.0)
    axes[0].plot(xs, y_values(rows, 'g_kd_norm'), label='||g_kd||', linewidth=2.0)
    axes[0].plot(xs, y_values(rows, 'g_re_norm'), label='||g_re||', linewidth=2.0)
    axes[0].set_ylabel('gradient norm')
    axes[0].set_title('Gradient Diagnostics')
    axes[0].legend(loc='best', frameon=True)

    axes[1].plot(
        xs, y_values(rows, 'cos_g_sup_g_kd'),
        label='cos(g_sup, g_kd)', linewidth=2.0)
    axes[1].plot(
        xs, y_values(rows, 'cos_g_sup_g_re'),
        label='cos(g_sup, g_re)', linewidth=2.0)
    if any(parse_float(row.get('cos_g_kd_g_re')) is not None for row in rows):
        axes[1].plot(
            xs, y_values(rows, 'cos_g_kd_g_re'),
            label='cos(g_kd, g_re)', linewidth=2.0)
    axes[1].set_ylabel('cosine similarity')
    axes[1].legend(loc='best', frameon=True)

    axes[2].plot(
        xs, y_values(rows, 'g_aux_pre_gate_norm'),
        label='||g_aux|| pre-gate', linewidth=2.0)
    axes[2].plot(
        xs, y_values(rows, 'g_aux_post_gate_norm'),
        label='||g_aux|| post-gate', linewidth=2.0)
    if any(parse_float(row.get('g_kd_pre_gate_norm')) is not None for row in rows):
        axes[2].plot(
            xs, y_values(rows, 'g_kd_pre_gate_norm'),
            label='||g_kd|| pre-gate', linewidth=1.5, alpha=0.85)
    if any(parse_float(row.get('g_re_pre_gate_norm')) is not None for row in rows):
        axes[2].plot(
            xs, y_values(rows, 'g_re_pre_gate_norm'),
            label='||g_re|| pre-gate', linewidth=1.5, alpha=0.85)
    axes[2].set_xlabel('global_iter')
    axes[2].set_ylabel('aux gradient norm')
    axes[2].legend(loc='best', frameon=True)

    save(fig, out_dir, 'gradient_diagnostics', formats)
    plt.close(fig)
    return True


def plot_gate(plt, rows: List[Dict[str, Any]], out_dir: Path,
              formats: List[str]) -> bool:
    if not rows:
        return False
    xs = x_values(rows)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True,
                             constrained_layout=True)
    mean = y_values(rows, 'gate_mean')
    min_values = y_values(rows, 'gate_min')
    max_values = y_values(rows, 'gate_max')
    axes[0].plot(xs, mean, label='gate_mean', linewidth=2.0)
    axes[0].fill_between(xs, min_values, max_values, alpha=0.2, label='[min, max]')
    axes[0].set_ylabel('gate value')
    axes[0].set_title('Gate Diagnostics')
    axes[0].legend(loc='best', frameon=True)

    axes[1].plot(xs, y_values(rows, 'ratio_raw'), label='ratio_raw', linewidth=2.0)
    axes[1].plot(xs, y_values(rows, 'ratio_z'), label='ratio_z', linewidth=2.0)
    axes[1].plot(xs, y_values(rows, 'kd_scale'), label='kd_scale', linewidth=2.0)
    axes[1].plot(xs, y_values(rows, 're_scale'), label='re_scale', linewidth=2.0)
    if any(parse_float(row.get('aux_pre_gate_value')) is not None for row in rows):
        axes[1].plot(
            xs, y_values(rows, 'aux_pre_gate_value'),
            label='aux pre-gate value', linewidth=1.5, alpha=0.85)
    if any(parse_float(row.get('aux_post_gate_value')) is not None for row in rows):
        axes[1].plot(
            xs, y_values(rows, 'aux_post_gate_value'),
            label='aux post-gate value', linewidth=1.5, alpha=0.85)
    axes[1].set_xlabel('global_iter')
    axes[1].set_ylabel('diagnostic value')
    axes[1].legend(loc='best', frameon=True)

    save(fig, out_dir, 'gate_diagnostics', formats)
    plt.close(fig)
    return True


def plot_re_runtime(plt, rows: List[Dict[str, Any]], out_dir: Path,
                    formats: List[str]) -> bool:
    if not rows:
        return False
    tracked_keys = [
        're_loss_raw',
        're_loss_pre_gate',
        're_loss_weighted',
        're_scale_value',
        're_scale_unclamped_value',
        're_pseudo_instances_total',
        're_pseudo_positive_images',
    ]
    if not any(has_any_value(rows, key) for key in tracked_keys) and \
            not any(parse_bool(row.get('re_schedule_active')) is not None or
                    parse_bool(row.get('re_in_total_loss')) is not None
                    for row in rows):
        return False

    xs = x_values(rows)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9.0), sharex=True,
                             constrained_layout=True)
    axes[0].plot(
        xs, y_values(rows, 're_loss_raw'),
        label='re_loss_raw', linewidth=2.0)
    axes[0].plot(
        xs, y_values(rows, 're_loss_pre_gate'),
        label='re_loss_pre_gate', linewidth=2.0)
    axes[0].plot(
        xs, y_values(rows, 're_loss_weighted'),
        label='re_loss_weighted', linewidth=2.0)
    axes[0].set_ylabel('loss value')
    axes[0].set_title('RE Runtime Diagnostics')
    axes[0].legend(loc='best', frameon=True)

    scale_key = 're_scale_value' if has_any_value(rows, 're_scale_value') \
        else 're_scale'
    axes[1].plot(
        xs, y_values(rows, scale_key),
        label=scale_key, linewidth=2.0)
    if has_any_value(rows, 're_scale_unclamped_value'):
        axes[1].plot(
            xs, y_values(rows, 're_scale_unclamped_value'),
            label='re_scale_unclamped_value', linewidth=2.0)
    axes[1].plot(
        xs, y_bool_values(rows, 're_schedule_active'),
        label='re_schedule_active', linewidth=1.8, alpha=0.85)
    axes[1].plot(
        xs, y_bool_values(rows, 're_in_total_loss'),
        label='re_in_total_loss', linewidth=1.8, alpha=0.85)
    axes[1].set_ylabel('scale / status')
    axes[1].legend(loc='best', frameon=True)

    axes[2].plot(
        xs, y_values(rows, 're_pseudo_instances_total'),
        label='re_pseudo_instances_total', linewidth=2.0)
    axes[2].plot(
        xs, y_values(rows, 're_pseudo_positive_images'),
        label='re_pseudo_positive_images', linewidth=2.0)
    axes[2].set_xlabel('global_iter')
    axes[2].set_ylabel('pseudo stats')
    axes[2].legend(loc='best', frameon=True)

    save(fig, out_dir, 're_runtime_diagnostics', formats)
    plt.close(fig)
    return True


def plot_teacher_student(plt, rows: List[Dict[str, Any]], out_dir: Path,
                         formats: List[str]) -> bool:
    if not rows:
        return False
    xs = x_values(rows)
    fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.8), constrained_layout=True)
    for key, label in [
            ('cls_discrepancy', 'cls discrepancy'),
            ('bbox_discrepancy', 'bbox discrepancy'),
            ('angle_discrepancy', 'angle discrepancy'),
            ('feature_discrepancy', 'feature discrepancy'),
            ('rotated_view_discrepancy', 'rotated-view discrepancy')]:
        ax.plot(xs, y_values(rows, key), label=label, linewidth=2.0)
    ax.set_xlabel('global_iter')
    ax.set_ylabel('discrepancy')
    ax.set_title('Teacher-Student Diagnostics')
    ax.legend(loc='best', frameon=True)

    save(fig, out_dir, 'teacher_student_diagnostics', formats)
    plt.close(fig)
    return True


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir) if args.out_dir else work_dir / 'diagnostics_figures'
    warnings: List[str] = []

    gradient_rows = read_csv_rows(work_dir / 'gradient_diagnostics.csv')
    gate_rows = read_csv_rows(work_dir / 'gate_diagnostics.csv')
    teacher_rows = read_csv_rows(work_dir / 'teacher_student_diagnostics.csv')

    gradient_expected = [
        'cos_g_kd_g_re',
        'g_kd_pre_gate_norm',
        'g_re_pre_gate_norm',
        'g_aux_pre_gate_norm',
        'g_aux_post_gate_norm',
        're_loss_raw',
        're_loss_pre_gate',
        're_loss_weighted',
        're_scale_value',
        're_scale_unclamped_value',
        're_schedule_active',
        're_pseudo_instances_total',
        're_pseudo_positive_images',
    ]
    gate_expected = [
        'aux_pre_gate_value',
        'aux_post_gate_value',
    ]
    missing_gradient = missing_columns(gradient_rows, gradient_expected)
    missing_gate = missing_columns(gate_rows, gate_expected)
    if missing_gradient:
        warnings.append(
            'gradient_diagnostics.csv missing columns: ' +
            ', '.join(missing_gradient))
    if missing_gate:
        warnings.append(
            'gate_diagnostics.csv missing columns: ' +
            ', '.join(missing_gate))
    write_warnings(out_dir / 'diagnostics_warnings.txt', warnings)

    try:
        plt = init_matplotlib()
    except ModuleNotFoundError as exc:
        print(f'Warning: matplotlib unavailable ({exc}); skipped figure generation.')
        for message in warnings:
            print('Warning: ' + message)
        return

    generated = []
    if plot_gradient(plt, gradient_rows, out_dir, args.formats):
        generated.append('gradient_diagnostics')
    if plot_gate(plt, gate_rows, out_dir, args.formats):
        generated.append('gate_diagnostics')
    if plot_re_runtime(plt, gradient_rows, out_dir, args.formats):
        generated.append('re_runtime_diagnostics')
    if plot_teacher_student(plt, teacher_rows, out_dir, args.formats):
        generated.append('teacher_student_diagnostics')

    if generated:
        print('Generated: ' + ', '.join(generated))
    else:
        print('No diagnostics CSV found; nothing generated.')
    for message in warnings:
        print('Warning: ' + message)


if __name__ == '__main__':
    main()
