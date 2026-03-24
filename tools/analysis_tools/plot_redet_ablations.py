import argparse
import csv
import json
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(__file__), '..', '..')))


CORE_VARIANTS = ['plain', 'decoupled', 'kd', 're', 'kd+re']


def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot bar/curve/scatter figures from ablation_summary.csv.')
    parser.add_argument(
        '--summary-csv', required=True, help='Path to ablation_summary.csv.')
    parser.add_argument(
        '--out-dir', required=True, help='Directory to save figures.')
    parser.add_argument(
        '--formats',
        nargs='+',
        default=['png'],
        choices=['png', 'pdf'],
        help='Output figure formats.')
    return parser.parse_args()


def load_summary(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open('r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(row)
    return rows


def parse_bool(value: Any) -> Optional[bool]:
    if value in ('True', 'true', True):
        return True
    if value in ('False', 'false', False):
        return False
    return None


def parse_float(value: Any) -> Optional[float]:
    if value in (None, '', 'None'):
        return None
    return float(value)


def parse_int(value: Any) -> Optional[int]:
    if value in (None, '', 'None'):
        return None
    return int(float(value))


def variant_name(row: Dict[str, Any]) -> str:
    decouple = parse_bool(row.get('decoupled'))
    kd = parse_bool(row.get('kd'))
    re_enabled = parse_bool(row.get('re'))
    if decouple is False and not kd and not re_enabled:
        return 'plain'
    if decouple and not kd and not re_enabled:
        return 'decoupled'
    if decouple and kd and not re_enabled:
        return 'kd'
    if decouple and not kd and re_enabled:
        return 're'
    if decouple and kd and re_enabled:
        return 'kd+re'
    return 'other'


def load_epoch_rows(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    metrics_path = row.get('metrics_epoch_path')
    if not metrics_path:
        return []
    path = Path(metrics_path)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding='utf-8'))
    return payload.get('epochs', [])


def save_figure(fig, out_dir: Path, stem: str, formats: List[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(out_dir / f'{stem}.{fmt}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_main_bar(rows: List[Dict[str, Any]], out_dir: Path, formats: List[str]) -> None:
    filtered = []
    for row in rows:
        if variant_name(row) not in CORE_VARIANTS:
            continue
        if parse_int(row.get('kd_stop')) is not None or parse_int(row.get('re_stop')) is not None:
            continue
        filtered.append(row)

    fig, ax = plt.subplots(figsize=(10, 5))
    probe0_vals = []
    probe1_vals = []
    for variant in CORE_VARIANTS:
        probe0 = next((parse_float(row.get('best_mAP')) for row in filtered
                       if variant_name(row) == variant and parse_bool(row.get('probe')) is False), None)
        probe1 = next((parse_float(row.get('best_mAP')) for row in filtered
                       if variant_name(row) == variant and parse_bool(row.get('probe')) is True), None)
        probe0_vals.append(probe0 or 0.0)
        probe1_vals.append(probe1 or 0.0)

    xs = list(range(len(CORE_VARIANTS)))
    width = 0.36
    ax.bar([x - width / 2 for x in xs], probe0_vals, width=width, label='probe off')
    ax.bar([x + width / 2 for x in xs], probe1_vals, width=width, label='probe on')
    ax.set_xticks(xs)
    ax.set_xticklabels(CORE_VARIANTS)
    ax.set_ylabel('best mAP')
    ax.set_title('ReDet Main Ablation')
    ax.legend()
    save_figure(fig, out_dir, 'main_bar', formats)


def plot_map_curves(rows: List[Dict[str, Any]], out_dir: Path, formats: List[str]) -> None:
    selected = [row for row in rows if variant_name(row) in CORE_VARIANTS and load_epoch_rows(row)]
    selected = selected[:6]
    if not selected:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    for row in selected:
        epochs = load_epoch_rows(row)
        xs = [item['epoch'] for item in epochs if item.get('val_mAP') is not None]
        ys = [item['val_mAP'] for item in epochs if item.get('val_mAP') is not None]
        if xs and ys:
            ax.plot(xs, ys, label=row.get('method_name'))
    ax.set_xlabel('epoch')
    ax.set_ylabel('mAP')
    ax.set_title('mAP vs Epoch')
    ax.legend(fontsize=8)
    save_figure(fig, out_dir, 'map_vs_epoch', formats)


def plot_loss_curves(rows: List[Dict[str, Any]], out_dir: Path, formats: List[str]) -> None:
    target = next(
        (row for row in rows
         if row.get('method_name') in ('redet_decoupled_kdre_probe1', 'redet_decouple_kdre_probe1')),
        None)
    if target is None:
        target = next((row for row in rows if load_epoch_rows(row)), None)
    if target is None:
        return

    epochs = load_epoch_rows(target)
    if not epochs:
        return

    xs = [item['epoch'] for item in epochs]
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    kd_loss = []
    for item in epochs:
        components = [
            item.get('kd_cls_loss'),
            item.get('kd_bbox_loss'),
            item.get('kd_angle_loss'),
            item.get('feature_distill_loss'),
        ]
        components = [value for value in components if value is not None]
        kd_loss.append(sum(components) if components else None)
    plots = [
        ('total_loss', 'Total Loss', axes[0][0], None),
        ('detector_loss', 'Detector Loss', axes[0][1], None),
        ('probe_loss', 'Probe Loss', axes[1][0], None),
        ('re_loss', 'RE Loss', axes[1][1], None),
        ('kd_loss', 'KD Loss', axes[2][0], kd_loss),
    ]
    for key, title, axis, override in plots:
        ys = override if override is not None else [item.get(key) for item in epochs]
        axis.plot(xs, ys)
        axis.set_title(title)
        axis.set_xlabel('epoch')
    axes[2][1].axis('off')
    fig.suptitle(f"Loss vs Epoch: {target.get('method_name')}")
    save_figure(fig, out_dir, 'loss_vs_epoch', formats)


def plot_strategy(rows: List[Dict[str, Any]], out_dir: Path, formats: List[str]) -> None:
    strategy_rows = [
        row for row in rows
        if parse_int(row.get('kd_stop')) is not None or
        parse_int(row.get('re_stop')) is not None or
        parse_int(row.get('kd_start')) not in (None, 5) or
        parse_int(row.get('re_start')) not in (None, 10)
    ]
    if not strategy_rows:
        return

    labels = []
    values = []
    for row in strategy_rows:
        labels.append(row.get('method_name'))
        values.append(parse_float(row.get('best_mAP')) or 0.0)

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.8), 4))
    ax.bar(labels, values)
    ax.set_ylabel('best mAP')
    ax.set_title('Training Strategy Ablation')
    ax.tick_params(axis='x', rotation=30)
    save_figure(fig, out_dir, 'strategy_ablation', formats)


def plot_gate(rows: List[Dict[str, Any]], out_dir: Path, formats: List[str]) -> None:
    gate_rows = [
        row for row in rows
        if row.get('gate_mode') in ('off', 'gaussian', 'simple') and
        variant_name(row) == 'kd+re' and parse_bool(row.get('probe')) is True
    ]
    if not gate_rows:
        return

    best_by_gate: Dict[str, float] = {}
    for gate_mode in ('off', 'gaussian', 'simple'):
        values = [
            parse_float(row.get('best_mAP')) for row in gate_rows
            if row.get('gate_mode') == gate_mode and parse_float(row.get('best_mAP')) is not None
        ]
        if values:
            best_by_gate[gate_mode] = max(values)

    if not best_by_gate:
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(list(best_by_gate.keys()), list(best_by_gate.values()))
    ax.set_ylabel('best mAP')
    ax.set_title('Ratio Gate Ablation')
    save_figure(fig, out_dir, 'gate_ablation', formats)


def plot_speed_map(rows: List[Dict[str, Any]], out_dir: Path, formats: List[str]) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    plotted = False
    for row in rows:
        fps = parse_float(row.get('fps'))
        best_map = parse_float(row.get('best_mAP'))
        if fps is None or best_map is None:
            continue
        plotted = True
        ax.scatter([fps], [best_map], label=row.get('method_name'))
        ax.annotate(row.get('method_name'), (fps, best_map), fontsize=8)
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel('FPS')
    ax.set_ylabel('best mAP')
    ax.set_title('Speed vs Accuracy')
    save_figure(fig, out_dir, 'speed_vs_map', formats)


def main():
    global plt
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            'plot_redet_ablations.py requires matplotlib in the active '
            'Python environment.') from exc

    args = parse_args()
    out_dir = Path(args.out_dir)
    rows = load_summary(Path(args.summary_csv))

    plot_main_bar(rows, out_dir, args.formats)
    plot_map_curves(rows, out_dir, args.formats)
    plot_loss_curves(rows, out_dir, args.formats)
    plot_strategy(rows, out_dir, args.formats)
    plot_gate(rows, out_dir, args.formats)
    plot_speed_map(rows, out_dir, args.formats)
    print(f'Plots saved under {out_dir.resolve()}')


if __name__ == '__main__':
    main()
