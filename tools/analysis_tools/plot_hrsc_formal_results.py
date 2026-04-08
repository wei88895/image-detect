import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple


DEFAULT_RUNS = [
    ('frozen_decoupled_baseline',
     'redet_decoupled_probe0_formal_anchorcmp_v1'),
    ('anchor_release_baseline',
     'redet_anchor_release_probe0_formal_v1'),
    ('anchor_release_kd',
     'redet_anchor_release_kd_probe0_formal_v1'),
    ('frozen_decoupled_kdre_student',
     'redet_hrsc_decoupled_kdre_probe0_reactive_student_formal_v1'),
    ('frozen_decoupled_kdre_coupling_student',
     'redet_hrsc_decoupled_kdre_coupling_probe0_reactive_student_formal_v1'),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Build HRSC formal comparison tables and figures.')
    parser.add_argument(
        '--work-dir-root',
        default='work_dirs',
        help='Root directory containing experiment work dirs.')
    parser.add_argument(
        '--out-dir',
        default='output_8',
        help='Directory to receive tables/figures/artifacts.')
    return parser.parse_args()


def read_json(path: Path) -> Dict:
    with path.open('r', encoding='utf-8') as file:
        return json.load(file)


def load_curve(metrics_csv: Path) -> Tuple[List[int], List[float]]:
    epochs: List[int] = []
    maps: List[float] = []
    with metrics_csv.open('r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            epoch = row.get('epoch')
            value = row.get('val_mAP') or row.get('mAP') or row.get(
                'test_mAP')
            if not epoch or not value:
                continue
            epochs.append(int(float(epoch)))
            maps.append(float(value))
    return epochs, maps


def write_outputs(out_dir: Path, rows: List[Dict], curves: Dict[str, Dict]):
    import matplotlib.pyplot as plt

    tables_dir = out_dir / 'tables'
    figures_dir = out_dir / 'figures'
    artifacts_dir = out_dir / 'artifacts'
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())
    csv_path = tables_dir / 'table01_hrsc_formal_progress_comparison.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    (tables_dir / 'table01_hrsc_formal_progress_comparison.json').write_text(
        json.dumps(rows, indent=2), encoding='utf-8')

    md_lines = [
        '| Label | Exp | Teacher Stability | KD | RE | Coupling | RE Branch | '
        'Best mAP | Best Epoch | Final mAP | Final Epoch |',
        '|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|',
    ]
    for row in rows:
        md_lines.append(
            f"| {row['label']} | {row['experiment_name']} | "
            f"{row['teacher_stability_enabled']} | {row['use_kd']} | "
            f"{row['use_re']} | {row['use_coupling']} | "
            f"{row['re_target_branch']} | {row['best_mAP']:.4f} | "
            f"{row['best_epoch']} | {row['final_mAP']:.4f} | "
            f"{row['final_epoch']} |")
    (tables_dir / 'table01_hrsc_formal_progress_comparison.md').write_text(
        '\n'.join(md_lines), encoding='utf-8')

    labels = [row['label'] for row in rows]
    best_vals = [row['best_mAP'] for row in rows]
    final_vals = [row['final_mAP'] for row in rows]

    fig, ax = plt.subplots(figsize=(12, 5))
    xs = list(range(len(labels)))
    width = 0.36
    ax.bar([x - width / 2 for x in xs],
           best_vals,
           width=width,
           label='Best mAP',
           color='#295f98')
    ax.bar([x + width / 2 for x in xs],
           final_vals,
           width=width,
           label='Final mAP',
           color='#d96c06')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.set_ylabel('mAP')
    ax.set_title('HRSC Formal Comparison: Best vs Final mAP')
    ax.legend()
    ax.set_ylim(min(best_vals + final_vals) - 0.03, max(best_vals) + 0.02)
    fig.tight_layout()
    fig.savefig(figures_dir / 'fig01_hrsc_formal_best_vs_final.png',
                dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = {
        'frozen_decoupled_baseline': '#1f77b4',
        'anchor_release_baseline': '#ff7f0e',
        'anchor_release_kd': '#2ca02c',
        'frozen_decoupled_kdre_student': '#d62728',
        'frozen_decoupled_kdre_coupling_student': '#9467bd',
    }
    for label, data in curves.items():
        if not data['epochs']:
            continue
        ax.plot(data['epochs'],
                data['maps'],
                marker='o',
                markersize=3,
                linewidth=2,
                label=label,
                color=colors.get(label))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation mAP')
    ax.set_title('HRSC Formal Validation mAP vs Epoch')
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / 'fig02_hrsc_formal_map_vs_epoch.png', dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    work_root = Path(args.work_dir_root)
    out_dir = Path(args.out_dir)

    rows: List[Dict] = []
    curves: Dict[str, Dict] = {}

    for label, run_name in DEFAULT_RUNS:
        run_dir = work_root / run_name
        summary = read_json(run_dir / 'final_summary.json')
        rows.append({
            'label':
            label,
            'experiment_name':
            summary.get('experiment_name', run_name),
            'teacher_stability_enabled':
            summary.get('teacher_stability_enabled'),
            'teacher_stability_runtime_state':
            summary.get('teacher_stability_runtime_state'),
            'use_kd':
            summary.get('use_kd'),
            'use_re':
            summary.get('use_re'),
            'use_coupling':
            summary.get('use_coupling', False),
            're_target_branch':
            summary.get('re_target_branch'),
            'best_mAP':
            summary.get('best_mAP', summary.get('best_metric_value')),
            'best_epoch':
            summary.get('best_epoch', summary.get('best_metric_epoch')),
            'final_mAP':
            summary.get('final_epoch_mAP',
                        summary.get('last_metric_value')),
            'final_epoch':
            summary.get('final_epoch', summary.get('last_metric_epoch')),
        })
        epochs, maps = load_curve(run_dir / 'metrics_epoch.csv')
        curves[label] = {
            'epochs': epochs,
            'maps': maps,
        }

    write_outputs(out_dir, rows, curves)
    print(f'Wrote HRSC formal comparison outputs to {out_dir.resolve()}')


if __name__ == '__main__':
    main()
