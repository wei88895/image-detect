from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from common import (
    CORE_METHOD_GROUPS,
    WarningCollector,
    build_short_label,
    compute_mean_std,
    format_value,
    load_summary_rows,
    parse_bool,
    parse_float,
    parse_int,
    read_json,
    write_json,
)


GROUP_COLORS = {
    'plain': '#7f7f7f',
    'decoupled': '#4c78a8',
    'kd': '#f58518',
    're': '#54a24b',
    'kd+re': '#e45756',
    'unknown': '#9d9d9d',
}
PROBE_BAR_COLORS = {
    False: '#4c78a8',
    True: '#f58518',
    None: '#c7c7c7',
}
PROBE_MARKERS = {
    False: 's',
    True: 'o',
    None: 'X',
}
PAPER_CURVE_LABELS = {
    'redet_plain_probe0': 'plain',
    'redet_decoupled_probe0': 'decoupled',
    'redet_decoupled_kd_probe0': 'kd',
    'redet_decoupled_re_probe0': 'legacy RE (inactive)',
    'redet_decoupled_re_probe0_reactive_student': 'active RE->student',
    'redet_decoupled_re_probe1_reactive_probe': 'active RE->probe',
    'redet_decoupled_kdre_probe0': 'legacy KD+RE (inactive)',
    'redet_decoupled_kdre_probe0_reactive_student': 'active KD+RE->student',
    'redet_decouple_kdre_probe1_retry_20260317_143908': 'KD+RE->probe',
}
PAPER_PANEL_COLORS = {
    'plain': GROUP_COLORS['plain'],
    'decoupled': GROUP_COLORS['decoupled'],
    'kd': GROUP_COLORS['kd'],
    'legacy RE (inactive)': '#7cb342',
    'active RE->student': GROUP_COLORS['kd+re'],
    'active RE->probe': GROUP_COLORS['re'],
    'legacy KD+RE (inactive)': '#f28e8c',
    'active KD+RE->student': GROUP_COLORS['kd+re'],
    'KD+RE->probe': '#b279a2',
}
PAPER_LINESTYLES = {
    'legacy RE (inactive)': '--',
    'legacy KD+RE (inactive)': '--',
}
SCHEDULE_STYLES = {
    'kd_start_epoch': dict(color='#4c78a8', linestyle='--', alpha=0.22),
    're_start_epoch': dict(color='#54a24b', linestyle='--', alpha=0.22),
    'kd_stop_epoch': dict(color='#4c78a8', linestyle=':', alpha=0.25),
    're_stop_epoch': dict(color='#54a24b', linestyle=':', alpha=0.25),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate paper/report-style figures from plot_ready_summary.')
    parser.add_argument('--summary', required=True, help='plot_ready_summary.csv or json')
    parser.add_argument('--out-dir', required=True, help='Directory for figure outputs')
    parser.add_argument(
        '--formats',
        nargs='+',
        default=['png', 'pdf'],
        choices=['png', 'pdf'],
        help='Output figure formats.')
    parser.add_argument(
        '--speed-axis',
        default='fps',
        choices=['fps', 'latency'],
        help='Speed axis used by fig06.')
    parser.add_argument(
        '--smooth-window',
        type=int,
        default=0,
        help='Optional moving-average window for epoch curves. Default keeps raw values.')
    parser.add_argument(
        '--warnings-path',
        default=None,
        help='Optional warnings file. Defaults to <out-dir>/plotting_warnings.txt')
    return parser.parse_args()


def init_matplotlib():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'figure.dpi': 180,
        'savefig.dpi': 320,
        'font.size': 10,
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.18,
        'grid.linestyle': '--',
    })
    return plt


def save_figure(fig, out_dir: Path, stem: str, formats: Sequence[str]) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: List[str] = []
    for fmt in formats:
        path = out_dir / f'{stem}.{fmt}'
        fig.savefig(path, bbox_inches='tight')
        outputs.append(str(path.resolve()))
    return outputs


def row_label(row: Dict[str, Any]) -> str:
    return str(row.get('short_label') or row.get('experiment_name') or row.get('method_name'))


def paper_curve_label(row: Dict[str, Any]) -> str:
    experiment_name = str(row.get('experiment_name') or '')
    return PAPER_CURVE_LABELS.get(experiment_name, row_label(row))


def is_re_effective_row(row: Dict[str, Any]) -> bool:
    method_group = str(row.get('method_group') or '')
    if method_group not in {'re', 'kd+re'}:
        return True
    if parse_bool(row.get('re_requested')) is False:
        return True
    return parse_bool(row.get('re_active')) is True


def load_epoch_rows(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    epoch_path = row.get('epoch_data_path')
    if not epoch_path:
        return []
    payload = read_json(epoch_path)
    if not payload:
        return []
    return payload.get('epochs', [])


def extract_xy(rows: Sequence[Dict[str, Any]], y_key: str) -> Tuple[List[int], List[float]]:
    xs: List[int] = []
    ys: List[float] = []
    for row in rows:
        x = parse_int(row.get('epoch'))
        y = parse_float(row.get(y_key))
        if x is None or y is None:
            continue
        xs.append(x)
        ys.append(y)
    return xs, ys


def smooth(values: List[float], window: int) -> List[float]:
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window, dtype=np.float64) / float(window)
    padded = np.pad(np.array(values, dtype=np.float64), (window - 1, 0), mode='edge')
    smoothed = np.convolve(padded, kernel, mode='valid')
    return smoothed.tolist()


def add_schedule_lines(ax, rows: Sequence[Dict[str, Any]]) -> None:
    seen_labels = set()
    for key, style in SCHEDULE_STYLES.items():
        values = sorted({
            parse_int(row.get(key)) for row in rows
            if parse_int(row.get(key)) is not None
        })
        for value in values:
            label = f'{key.replace("_epoch", "")}={value}'
            kwargs = dict(style)
            if label in seen_labels:
                kwargs['label'] = None
            else:
                kwargs['label'] = label
            ax.axvline(value, **kwargs)
            seen_labels.add(label)


def runtime_state_rank(row: Dict[str, Any]) -> int:
    state = str(row.get('re_runtime_state') or '')
    if state == 'effective_in_total_loss':
        return 4
    if state.startswith('branch_selected'):
        return 3
    if state.startswith('inactive'):
        return 2
    if state == 'not_requested':
        return 1
    return 0


def choose_named_curve(rows: Sequence[Dict[str, Any]],
                       experiment_names: Sequence[str],
                       warnings: WarningCollector,
                       panel_name: str,
                       required_state: Optional[str] = None) -> Optional[Dict[str, Any]]:
    candidates = [
        row for row in rows
        if str(row.get('experiment_name') or '') in set(experiment_names) and load_epoch_rows(row)
    ]
    if required_state is not None:
        filtered = [row for row in candidates if str(row.get('re_runtime_state') or '') == required_state]
        if filtered:
            candidates = filtered
    if not candidates:
        warnings.add('fig02', f'{panel_name}: missing curve for {", ".join(experiment_names)}')
        return None
    return max(
        candidates,
        key=lambda item: (
            runtime_state_rank(item),
            parse_float(item.get('best_mAP')) or -1.0))


def select_main_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates = [
        row for row in rows
        if row.get('model_family') == 'redet' and row.get('method_group') in CORE_METHOD_GROUPS
    ]
    if not candidates:
        candidates = [row for row in rows if row.get('method_group') in CORE_METHOD_GROUPS]
    filtered = []
    for row in candidates:
        kd_stop = parse_int(row.get('kd_stop_epoch'))
        re_stop = parse_int(row.get('re_stop_epoch'))
        if kd_stop is None and re_stop is None and row.get('schedule_label') in {'standard', 'unknown'}:
            if is_re_effective_row(row):
                filtered.append(row)
    return filtered or candidates


def plot_main_ablation(plt, rows: Sequence[Dict[str, Any]], out_dir: Path,
                       formats: Sequence[str], warnings: WarningCollector) -> List[str]:
    selected = select_main_rows(rows)
    best_map: Dict[Tuple[str, Optional[bool]], Dict[str, Any]] = {}
    for group in CORE_METHOD_GROUPS:
        for probe in (False, True):
            group_rows = [
                row for row in selected
                if row.get('method_group') == group and parse_bool(row.get('probe_on')) is probe
            ]
            if group_rows:
                best_map[(group, probe)] = max(
                    group_rows,
                    key=lambda item: parse_float(item.get('best_mAP')) or -1.0)
            else:
                warnings.add('fig01', f'missing bar for group={group}, probe_on={probe}')

    fig, ax = plt.subplots(figsize=(10.8, 5.8), constrained_layout=True)
    xs = np.arange(len(CORE_METHOD_GROUPS))
    width = 0.34
    all_values = [
        parse_float(row.get('best_mAP')) for row in best_map.values()
        if parse_float(row.get('best_mAP')) is not None
    ]
    y_max = max(all_values) * 1.12 if all_values else 1.0

    for offset, probe in [(-width / 2, False), (width / 2, True)]:
        heights: List[float] = []
        missing_flags: List[bool] = []
        for group in CORE_METHOD_GROUPS:
            row = best_map.get((group, probe))
            value = parse_float(row.get('best_mAP')) if row else None
            heights.append(0.0 if value is None else value)
            missing_flags.append(value is None)
        bars = ax.bar(
            xs + offset,
            heights,
            width=width,
            color=PROBE_BAR_COLORS[probe],
            edgecolor='#222222',
            linewidth=1.0,
            label='probe on' if probe else 'probe off')
        for bar, missing, height in zip(bars, missing_flags, heights):
            if missing:
                bar.set_facecolor('#ffffff')
                bar.set_hatch('//')
                bar.set_edgecolor('#a0a0a0')
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    max(y_max * 0.03, 0.01),
                    'NA',
                    ha='center',
                    va='bottom',
                    fontsize=9,
                    color='#6f6f6f',
                    rotation=90)
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + y_max * 0.015,
                    f'{height:.4f}',
                    ha='center',
                    va='bottom',
                    fontsize=9)

    ax.set_xticks(xs)
    ax.set_xticklabels(CORE_METHOD_GROUPS)
    ax.set_ylabel('best mAP')
    ax.set_title('ReDet Main Ablation: Probe Off vs Probe On')
    ax.set_ylim(0, y_max)
    ax.legend(loc='upper left', frameon=True)
    return save_figure(fig, out_dir, 'fig01_redet_main_ablation', formats)


def select_compare_rows(rows: Sequence[Dict[str, Any]],
                        desired: Sequence[Tuple[str, Optional[bool]]],
                        min_curves: int,
                        warnings: WarningCollector,
                        panel_name: str) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen_ids = set()
    for group, probe in desired:
        candidates = [
            row for row in rows
            if row.get('method_group') == group and load_epoch_rows(row) and
            (probe is None or parse_bool(row.get('probe_on')) is probe) and
            is_re_effective_row(row)
        ]
        if candidates:
            best_row = max(candidates, key=lambda item: parse_float(item.get('best_mAP')) or -1.0)
            selected.append(best_row)
            seen_ids.add(best_row.get('record_id'))
        else:
            warnings.add('fig02', f'{panel_name}: missing canonical curve for {group}, probe={probe}')

    if len(selected) < min_curves:
        supplements = [
            row for row in rows
            if load_epoch_rows(row) and row.get('record_id') not in seen_ids
        ]
        supplements.sort(key=lambda item: parse_float(item.get('best_mAP')) or -1.0, reverse=True)
        for row in supplements:
            selected.append(row)
            seen_ids.add(row.get('record_id'))
            if len(selected) >= min_curves:
                warnings.add('fig02', f'{panel_name}: supplemented with {row_label(row)}')
                break
    return selected


def plot_epoch_compare(plt, rows: Sequence[Dict[str, Any]], out_dir: Path,
                       formats: Sequence[str], smooth_window: int,
                       warnings: WarningCollector) -> List[str]:
    panels = [
        (
            '(a) Requested vs effective RE',
            [
                dict(names=['redet_decoupled_probe0']),
                dict(names=['redet_decoupled_re_probe0']),
                dict(names=['redet_decoupled_re_probe0_reactive_student'],
                     required_state='effective_in_total_loss'),
            ],
        ),
        (
            '(b) RE branch placement',
            [
                dict(names=['redet_decoupled_probe0']),
                dict(names=['redet_decoupled_re_probe0_reactive_student'],
                     required_state='effective_in_total_loss'),
                dict(names=['redet_decoupled_re_probe1_reactive_probe'],
                     required_state='effective_in_total_loss'),
            ],
        ),
        (
            '(c) Student-path instability',
            [
                dict(names=['redet_decoupled_probe0']),
                dict(names=['redet_decoupled_kd_probe0']),
                dict(names=['redet_decoupled_kdre_probe0_reactive_student'],
                     required_state='effective_in_total_loss'),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 4.9), sharey=True)
    handles = []
    labels = []
    plotted_any = False
    for axis, (title, specs) in zip(axes, panels):
        selected = []
        for spec in specs:
            row = choose_named_curve(
                rows,
                spec['names'],
                warnings,
                title,
                required_state=spec.get('required_state'))
            if row is not None:
                selected.append(row)
        unique_rows = []
        seen = set()
        for row in selected:
            key = str(row.get('record_id') or row.get('experiment_name') or row.get('method_name'))
            if key in seen:
                continue
            unique_rows.append(row)
            seen.add(key)
        for row in unique_rows:
            epochs = load_epoch_rows(row)
            xs, ys = extract_xy(epochs, 'val_mAP')
            if len(xs) < 2:
                continue
            plotted_any = True
            if smooth_window > 1:
                ys = smooth(ys, smooth_window)
            label = paper_curve_label(row)
            line, = axis.plot(
                xs,
                ys,
                linewidth=2.0,
                label=label,
                color=PAPER_PANEL_COLORS.get(
                    label,
                    GROUP_COLORS.get(str(row.get('method_group')), GROUP_COLORS['unknown'])),
                linestyle=PAPER_LINESTYLES.get(label, '-'))
            if label not in labels:
                handles.append(line)
                labels.append(label)
        add_schedule_lines(axis, unique_rows)
        axis.set_title(title)
        axis.set_xlabel('epoch')
        axis.set_ylabel('best mAP')
    fig.subplots_adjust(bottom=0.26, wspace=0.12)
    if handles:
        fig.legend(
            handles,
            labels,
            loc='lower center',
            ncol=4,
            frameon=True,
            bbox_to_anchor=(0.5, 0.02))
    if not plotted_any:
        warnings.add('fig02', 'no epoch curves available; skip fig02')
        plt.close(fig)
        return []
    return save_figure(fig, out_dir, 'fig02_map_vs_epoch_main_compare', formats)


def choose_loss_target(rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    candidates = [
        row for row in rows
        if row.get('model_family') == 'redet' and row.get('method_group') == 'kd+re' and
        load_epoch_rows(row) and is_re_effective_row(row)
    ]
    if not candidates:
        candidates = [row for row in rows if load_epoch_rows(row)]
    if not candidates:
        return None
    return max(candidates, key=lambda item: parse_float(item.get('best_mAP')) or -1.0)


def plot_loss_decomposition(plt, rows: Sequence[Dict[str, Any]], out_dir: Path,
                            formats: Sequence[str], warnings: WarningCollector) -> List[str]:
    target = choose_loss_target(rows)
    if target is None:
        warnings.add('fig03', 'no experiment with epoch losses found; skip fig03')
        return []
    epochs = load_epoch_rows(target)
    x_values = [parse_int(row.get('epoch')) for row in epochs if parse_int(row.get('epoch')) is not None]
    series = {
        'total_loss': [parse_float(row.get('total_loss')) for row in epochs],
        'detector_loss': [parse_float(row.get('detector_loss')) for row in epochs],
        'probe_loss': [parse_float(row.get('probe_loss')) for row in epochs],
        're_loss': [parse_float(row.get('re_loss')) for row in epochs],
        'ratio_penalty': [parse_float(row.get('ratio_penalty')) for row in epochs],
        'feature_distill_loss': [parse_float(row.get('feature_distill_loss')) for row in epochs],
    }
    kd_series = []
    for row in epochs:
        parts = [
            parse_float(row.get('kd_cls_loss')),
            parse_float(row.get('kd_bbox_loss')),
            parse_float(row.get('kd_angle_loss')),
            parse_float(row.get('feature_distill_loss')),
        ]
        valid = [value for value in parts if value is not None]
        kd_series.append(sum(valid) if valid else None)
    series['kd_loss'] = kd_series
    titles = {
        'total_loss': 'Total loss',
        'detector_loss': 'Detector supervision',
        'kd_loss': 'KD loss',
        're_loss': 'RE loss',
        'probe_loss': 'Probe loss',
        'ratio_penalty': 'Ratio penalty',
        'feature_distill_loss': 'Feature distill loss',
    }
    available = [
        key for key, values in series.items()
        if any(value is not None for value in values)
    ]
    if not available:
        warnings.add('fig03', f'no loss series available for {row_label(target)}')
        return []
    ncols = 2
    nrows = math.ceil(len(available) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.2, 3.8 * nrows), sharex=True,
                             constrained_layout=True)
    axes_list = np.atleast_1d(axes).flatten()
    for axis, key in zip(axes_list, available):
        y_values = [value if value is not None else np.nan for value in series[key]]
        axis.plot(x_values, y_values, linewidth=2.0, color=GROUP_COLORS.get(
            str(target.get('method_group')), GROUP_COLORS['unknown']))
        add_schedule_lines(axis, [target])
        axis.set_title(titles[key])
        axis.set_xlabel('epoch')
        axis.set_ylabel('loss')
    for axis in axes_list[len(available):]:
        axis.axis('off')
    probe_text = 'probe on' if parse_bool(target.get('probe_on')) else 'probe off'
    gate = target.get('ratio_gate_mode') or 'unknown'
    fig.suptitle(
        f'Loss Decomposition: {row_label(target)} | {probe_text} | gate={gate}',
        fontsize=14)
    stem = f"fig03_loss_decomposition_{target.get('record_id')}"
    return save_figure(fig, out_dir, stem, formats)


def plot_schedule_ablation(plt, rows: Sequence[Dict[str, Any]], out_dir: Path,
                           formats: Sequence[str], warnings: WarningCollector) -> List[str]:
    candidates = [
        row for row in rows
        if row.get('method_group') == 'kd+re' and parse_float(row.get('best_mAP')) is not None
        and is_re_effective_row(row)
    ]
    if len(candidates) < 2:
        warnings.add('fig04', 'insufficient schedule variants; skip fig04')
        return []
    best_by_schedule: Dict[str, Dict[str, Any]] = {}
    for row in candidates:
        schedule = str(row.get('schedule_label') or 'unknown')
        current = best_by_schedule.get(schedule)
        if current is None or (parse_float(row.get('best_mAP')) or -1.0) > (parse_float(current.get('best_mAP')) or -1.0):
            best_by_schedule[schedule] = row
    labels = list(best_by_schedule.keys())
    values = [parse_float(best_by_schedule[label].get('best_mAP')) or 0.0 for label in labels]
    colors = [GROUP_COLORS.get(str(best_by_schedule[label].get('method_group')), GROUP_COLORS['unknown'])
              for label in labels]
    fig, ax = plt.subplots(figsize=(max(8.5, len(labels) * 1.5), 4.8), constrained_layout=True)
    bars = ax.bar(labels, values, color=colors, edgecolor='#222222')
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f'{value:.4f}',
                ha='center', va='bottom', fontsize=9)
    ax.set_ylabel('best mAP')
    ax.set_title('Schedule Ablation: KD / RE Start-Stop Strategy')
    ax.tick_params(axis='x', rotation=20)
    return save_figure(fig, out_dir, 'fig04_schedule_ablation', formats)


def plot_gate_ablation(plt, rows: Sequence[Dict[str, Any]], out_dir: Path,
                       formats: Sequence[str], warnings: WarningCollector) -> List[str]:
    candidates = [
        row for row in rows
        if row.get('model_family') == 'redet' and row.get('method_group') == 'kd+re'
        and parse_bool(row.get('probe_on')) is True and is_re_effective_row(row)
    ]
    if not candidates:
        warnings.add('fig05', 'no kd+re probe-on ReDet experiments found for gate ablation')
        return []

    gate_stats: Dict[str, Tuple[float, float, int]] = {}
    for gate_mode in ('off', 'gaussian', 'simple'):
        values = [
            parse_float(row.get('best_mAP')) for row in candidates
            if row.get('ratio_gate_mode') == gate_mode and parse_float(row.get('best_mAP')) is not None
        ]
        if values:
            mean_value, std_value = compute_mean_std(values)
            gate_stats[gate_mode] = (mean_value, std_value, len(values))
        else:
            warnings.add('fig05', f'missing gate experiment for mode={gate_mode}')

    fig, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)
    labels = ['off', 'gaussian', 'simple']
    xs = np.arange(len(labels))
    bars = []
    for index, label in enumerate(labels):
        if label not in gate_stats:
            bar = ax.bar(index, 0.0, color='#ffffff', edgecolor='#999999', hatch='//', width=0.58)[0]
            ax.text(index, 0.02, 'NA', ha='center', va='bottom', fontsize=10, color='#6f6f6f')
            bars.append(bar)
            continue
        mean_value, std_value, count = gate_stats[label]
        bar = ax.bar(index, mean_value, yerr=std_value, color=GROUP_COLORS['kd+re'],
                     edgecolor='#222222', width=0.58, capsize=4)[0]
        ax.text(index, mean_value + 0.012, f'{mean_value:.4f}', ha='center', va='bottom', fontsize=9)
        if count > 1:
            ax.text(index, max(mean_value - 0.03, 0.02), f'n={count}', ha='center', va='top',
                    fontsize=8, color='#444444')
        bars.append(bar)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel('best mAP')
    ax.set_title('Ratio Gate Ablation')
    outputs = save_figure(fig, out_dir, 'fig05_ratio_gate_ablation', formats)

    target = choose_loss_target(candidates)
    if target is not None:
        epochs = load_epoch_rows(target)
        if epochs and any(parse_float(item.get('ratio_weight')) is not None for item in epochs):
            fig2, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
            xs_curve = [parse_int(item.get('epoch')) for item in epochs if parse_int(item.get('epoch')) is not None]
            ratio_weights = [parse_float(item.get('ratio_weight')) for item in epochs]
            distill_ratios = [parse_float(item.get('distill_ratio')) for item in epochs]
            axes[0].plot(xs_curve, [value if value is not None else np.nan for value in ratio_weights],
                         color='#4c78a8', linewidth=2.0)
            add_schedule_lines(axes[0], [target])
            axes[0].set_title('Gate weight vs epoch')
            axes[0].set_xlabel('epoch')
            axes[0].set_ylabel('ratio weight')
            valid_ratios = [value for value in distill_ratios if value is not None]
            if valid_ratios:
                axes[1].hist(valid_ratios, bins=min(12, max(4, len(valid_ratios) // 4)),
                             color='#f58518', edgecolor='#222222', alpha=0.85)
                axes[1].set_title('Distill ratio distribution')
                axes[1].set_xlabel('distill ratio')
                axes[1].set_ylabel('count')
                outputs.extend(save_figure(
                    fig2, out_dir, f"fig05b_gate_value_distribution_{target.get('record_id')}", formats))
    return outputs


def pareto_frontier(points: List[Tuple[float, float, Dict[str, Any]]], speed_axis: str
                    ) -> List[Tuple[float, float, Dict[str, Any]]]:
    frontier = []
    for x_value, y_value, row in points:
        dominated = False
        for other_x, other_y, _ in points:
            better_x = other_x >= x_value if speed_axis == 'fps' else other_x <= x_value
            if better_x and other_y >= y_value and (other_x != x_value or other_y != y_value):
                dominated = True
                break
        if not dominated:
            frontier.append((x_value, y_value, row))
    frontier.sort(key=lambda item: item[0], reverse=(speed_axis == 'fps'))
    return frontier


def plot_speed_accuracy(plt, rows: Sequence[Dict[str, Any]], out_dir: Path,
                        formats: Sequence[str], speed_axis: str,
                        warnings: WarningCollector) -> List[str]:
    x_key = 'fps' if speed_axis == 'fps' else 'latency_ms'
    plotted = []
    for row in rows:
        x_value = parse_float(row.get(x_key))
        y_value = parse_float(row.get('best_mAP'))
        if x_value is None or y_value is None:
            continue
        if not is_re_effective_row(row):
            continue
        plotted.append((x_value, y_value, row))
    if len(plotted) < 2:
        warnings.add('fig06', 'insufficient speed/accuracy points; skip fig06')
        return []

    fig, ax = plt.subplots(figsize=(9.2, 6.0), constrained_layout=True)
    for index, (x_value, y_value, row) in enumerate(plotted):
        marker = PROBE_MARKERS.get(parse_bool(row.get('probe_on')), PROBE_MARKERS[None])
        color = GROUP_COLORS.get(str(row.get('method_group')), GROUP_COLORS['unknown'])
        ax.scatter(x_value, y_value, s=74, marker=marker, color=color,
                   edgecolor='#222222', linewidth=0.7, alpha=0.9)
        dx = 6 if speed_axis == 'latency' else 0.12
        dy = 0.004 if index % 2 == 0 else -0.006
        ax.annotate(row_label(row), (x_value, y_value), xytext=(x_value + dx, y_value + dy),
                    textcoords='data', fontsize=8)
    frontier = pareto_frontier(plotted, speed_axis)
    if len(frontier) >= 2:
        ax.plot([item[0] for item in frontier], [item[1] for item in frontier],
                color='#222222', linewidth=1.3, linestyle='--', label='Pareto frontier')
    branches = sorted({str(row.get('speed_branch') or 'unknown') for _, _, row in plotted})
    targets = sorted({str(row.get('speed_target') or 'unknown') for _, _, row in plotted})
    ax.set_xlabel('FPS' if speed_axis == 'fps' else 'latency (ms)')
    ax.set_ylabel('best mAP')
    ax.set_title('Speed-Accuracy Trade-off')
    ax.legend(loc='lower right', frameon=True)
    ax.text(
        0.01,
        -0.16,
        f'Branches: {", ".join(branches)} | Speed sources: {", ".join(targets)}',
        transform=ax.transAxes,
        fontsize=8,
        color='#444444')
    return save_figure(fig, out_dir, 'fig06_speed_accuracy_tradeoff', formats)


def plot_seed_variance(plt, rows: Sequence[Dict[str, Any]], out_dir: Path,
                       formats: Sequence[str], warnings: WarningCollector) -> List[str]:
    grouped: Dict[str, List[Tuple[int, float, Dict[str, Any]]]] = {}
    for row in rows:
        seed = parse_int(row.get('seed'))
        best_map = parse_float(row.get('best_mAP'))
        if seed is None or best_map is None:
            continue
        grouped.setdefault(str(row.get('method_signature')), []).append((seed, best_map, row))

    valid_groups = []
    for group in grouped.values():
        distinct_seeds = {seed for seed, _, _ in group}
        if len(distinct_seeds) >= 2:
            valid_groups.append(group)
    if not valid_groups:
        warnings.add('fig08', 'No multi-seed results found; skip fig08.')
        return []

    labels = []
    means = []
    stds = []
    colors = []
    for group in valid_groups:
        values = [item[1] for item in group]
        labels.append(row_label(group[0][2]))
        mean_value, std_value = compute_mean_std(values)
        means.append(mean_value)
        stds.append(std_value)
        colors.append(GROUP_COLORS.get(str(group[0][2].get('method_group')), GROUP_COLORS['unknown']))
    fig, ax = plt.subplots(figsize=(max(8.5, len(labels) * 1.3), 4.8), constrained_layout=True)
    ax.bar(labels, means, yerr=stds, color=colors, edgecolor='#222222', capsize=4)
    ax.set_ylabel('best mAP')
    ax.set_title('Seed Variance')
    ax.tick_params(axis='x', rotation=20)
    return save_figure(fig, out_dir, 'fig08_seed_variance', formats)


def plot_re_active_vs_inactive_compare(plt, rows: Sequence[Dict[str, Any]], out_dir: Path,
                                       formats: Sequence[str],
                                       warnings: WarningCollector) -> List[str]:
    pairs = [
        ('redet_decoupled_re_probe0', 'redet_decoupled_re_probe0_reactive_student', 'RE / probe off'),
        ('redet_decoupled_kdre_probe0', 'redet_decoupled_kdre_probe0_reactive_student', 'KD+RE / probe off'),
    ]
    plot_rows = []
    for inactive_name, active_name, label in pairs:
        inactive = next(
            (row for row in rows if row.get('experiment_name') == inactive_name and
             parse_bool(row.get('re_active')) is False and parse_float(row.get('best_mAP')) is not None),
            None)
        active = next(
            (row for row in rows if row.get('experiment_name') == active_name and
             parse_bool(row.get('re_active')) is True and parse_float(row.get('best_mAP')) is not None),
            None)
        if inactive is None or active is None:
            warnings.add('fig_re_active_vs_inactive_compare',
                         f'missing pair for {label}; inactive={inactive is not None}, active={active is not None}')
            continue
        plot_rows.append((label, inactive, active))
    if not plot_rows:
        return []

    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    xs = np.arange(len(plot_rows))
    width = 0.34
    inactive_vals = [parse_float(item[1].get('best_mAP')) or 0.0 for item in plot_rows]
    active_vals = [parse_float(item[2].get('best_mAP')) or 0.0 for item in plot_rows]
    bars_inactive = ax.bar(xs - width / 2, inactive_vals, width=width, color='#bdbdbd',
                           edgecolor='#222222', label='RE inactive')
    bars_active = ax.bar(xs + width / 2, active_vals, width=width, color=GROUP_COLORS['re'],
                         edgecolor='#222222', label='RE active')
    for bars, values in ((bars_inactive, inactive_vals), (bars_active, active_vals)):
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f'{value:.4f}',
                    ha='center', va='bottom', fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([item[0] for item in plot_rows])
    ax.set_ylabel('best mAP')
    ax.set_title('RE Active vs Inactive: Probe-Off Comparison')
    ax.legend(loc='upper left', frameon=True)
    return save_figure(fig, out_dir, 'fig_re_active_vs_inactive_compare', formats)


def main() -> None:
    args = parse_args()
    plt = init_matplotlib()
    rows = load_summary_rows(args.summary)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings_path = Path(args.warnings_path) if args.warnings_path else Path(args.summary).resolve().parent / 'plotting_warnings.txt'
    warnings = WarningCollector()
    manifests: Dict[str, List[str]] = {}

    manifests['fig01'] = plot_main_ablation(plt, rows, out_dir, args.formats, warnings)
    manifests['fig02'] = plot_epoch_compare(
        plt, rows, out_dir, args.formats, args.smooth_window, warnings)
    manifests['fig03'] = plot_loss_decomposition(plt, rows, out_dir, args.formats, warnings)
    manifests['fig04'] = plot_schedule_ablation(plt, rows, out_dir, args.formats, warnings)
    manifests['fig05'] = plot_gate_ablation(plt, rows, out_dir, args.formats, warnings)
    manifests['fig06'] = plot_speed_accuracy(
        plt, rows, out_dir, args.formats, args.speed_axis, warnings)
    manifests['fig08'] = plot_seed_variance(plt, rows, out_dir, args.formats, warnings)
    manifests['fig_re_active_vs_inactive_compare'] = plot_re_active_vs_inactive_compare(
        plt, rows, out_dir, args.formats, warnings)

    label_map = {
        row.get('experiment_name'): row.get('short_label') or build_short_label(row)
        for row in rows if row.get('experiment_name')
    }
    write_json(out_dir / 'label_map.json', dict(label_map=label_map))
    write_json(out_dir / 'plot_manifest.json', manifests)
    warnings.write(warnings_path, append=True)
    generated = sum(len(paths) for paths in manifests.values())
    print(f'Generated {generated} figure files under {out_dir.resolve()}')
    print(f'Warnings appended to {warnings_path.resolve()}')


if __name__ == '__main__':
    main()
