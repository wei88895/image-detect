from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from common import CORE_METHOD_GROUPS, format_value, load_summary_rows, parse_bool


EXCLUDE_NAME_TOKENS = (
    'debug',
    'smoke',
    'audit',
)


TABLE_COLUMNS = [
    'experiment_name',
    'method_group',
    'probe_on',
    'gate_mode',
    're_target_branch',
    're_requested',
    're_active',
    're_inactive_reason',
    'kd_start_epoch',
    'kd_stop_epoch',
    're_start_epoch',
    're_stop_epoch',
    'best_mAP',
    'final_mAP',
    'best_epoch',
    'fps',
    'latency_ms',
    'output_dir',
    'config_path',
    'val_equals_test',
]

RUNTIME_TABLE_COLUMNS = [
    'paper_method',
    'experiment_name',
    'method_group',
    'probe_on',
    'gate_mode',
    're_target_branch',
    're_requested',
    're_active',
    're_runtime_state',
    're_runtime_first_schedule_active_iter',
    're_runtime_first_in_total_loss_iter',
    'best_mAP',
    'final_mAP',
    'best_epoch',
    'fps',
    'latency_ms',
    'output_dir',
    'config_path',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render report-ready ReDet ablation tables.')
    parser.add_argument('--summary', required=True, help='plot_ready_summary.csv or json')
    parser.add_argument('--out-dir', required=True, help='Directory for table outputs')
    return parser.parse_args()


def normalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return dict(
        experiment_name=row.get('experiment_name'),
        method_group=row.get('method_group'),
        probe_on=row.get('probe_on'),
        gate_mode=row.get('ratio_gate_mode'),
        re_target_branch=row.get('re_target_branch'),
        re_requested=row.get('re_requested'),
        re_active=row.get('re_active'),
        re_inactive_reason=row.get('re_inactive_reason'),
        kd_start_epoch=row.get('kd_start_epoch'),
        kd_stop_epoch=row.get('kd_stop_epoch'),
        re_start_epoch=row.get('re_start_epoch'),
        re_stop_epoch=row.get('re_stop_epoch'),
        best_mAP=row.get('best_mAP'),
        final_mAP=row.get('final_mAP'),
        best_epoch=row.get('best_epoch'),
        fps=row.get('fps'),
        latency_ms=row.get('latency_ms'),
        output_dir=row.get('output_dir'),
        config_path=row.get('config_path'),
        val_equals_test=row.get('val_equals_test_protocol'),
    )


def paper_method_label(row: Dict[str, Any]) -> str:
    method_group = row.get('method_group')
    probe_on = parse_bool(row.get('probe_on'))
    re_requested = parse_bool(row.get('re_requested'))
    re_active = parse_bool(row.get('re_active'))
    re_target_branch = row.get('re_target_branch')

    if method_group == 'plain':
        return 'ReDet plain'
    if method_group == 'decoupled':
        return 'ReDet + decoupled'
    if method_group == 'kd':
        return 'ReDet + decoupled + KD'
    if method_group == 're':
        if re_requested is True and re_active is False:
            return 'ReDet + decoupled + RE (legacy inactive)'
        if probe_on is False and re_target_branch == 'student':
            return 'ReDet + decoupled + RE (probe off, RE->student)'
        if probe_on is True and re_target_branch == 'probe':
            return 'ReDet + decoupled + RE (probe on, RE->probe)'
        return 'ReDet + decoupled + RE'
    if method_group == 'kd+re':
        if re_requested is True and re_active is False:
            return 'ReDet + decoupled + KD + RE (legacy inactive)'
        if probe_on is False and re_target_branch == 'student':
            return 'ReDet + decoupled + KD + RE (probe off, RE->student)'
        if probe_on is True and re_target_branch == 'probe':
            return 'ReDet + decoupled + KD + RE (probe on, RE->probe)'
        return 'ReDet + decoupled + KD + RE'
    return str(row.get('experiment_name') or 'unknown')


def normalize_runtime_row(row: Dict[str, Any]) -> Dict[str, Any]:
    normalized = normalize_row(row)
    normalized.update(
        paper_method=paper_method_label(row),
        re_runtime_state=row.get('re_runtime_state'),
        re_runtime_first_schedule_active_iter=row.get('re_runtime_first_schedule_active_iter'),
        re_runtime_first_in_total_loss_iter=row.get('re_runtime_first_in_total_loss_iter'),
    )
    return normalized


def row_priority(row: Dict[str, Any]) -> tuple:
    output_dir = str(row.get('output_dir') or '')
    complete_fields = sum(
        row.get(key) is not None
        for key in ('best_mAP', 'final_mAP', 'best_epoch', 'fps', 'latency_ms'))
    return (
        complete_fields,
        1 if 'work_dirs' in output_dir else 0,
        row.get('best_mAP') or -1.0,
    )


def runtime_sort_key(row: Dict[str, Any]) -> tuple:
    label = str(row.get('paper_method') or '')
    order = {
        'ReDet plain': 0,
        'ReDet + decoupled': 1,
        'ReDet + decoupled + KD': 2,
        'ReDet + decoupled + RE (legacy inactive)': 3,
        'ReDet + decoupled + RE (probe off, RE->student)': 4,
        'ReDet + decoupled + RE (probe on, RE->probe)': 5,
        'ReDet + decoupled + KD + RE (legacy inactive)': 6,
        'ReDet + decoupled + KD + RE (probe off, RE->student)': 7,
        'ReDet + decoupled + KD + RE (probe on, RE->probe)': 8,
    }
    return (
        order.get(label, 999),
        -(row.get('best_mAP') or -1.0),
        str(row.get('experiment_name') or ''),
    )


def should_skip_row(row: Dict[str, Any]) -> bool:
    if row.get('model_family') != 'redet':
        return True
    if row.get('method_group') not in CORE_METHOD_GROUPS:
        return True
    experiment_name = str(row.get('experiment_name') or '')
    output_dir = str(row.get('output_dir') or '')
    lowered = f'{experiment_name} {output_dir}'.lower()
    return any(token in lowered for token in EXCLUDE_NAME_TOKENS)


def filter_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if should_skip_row(row):
            continue
        method_group = row.get('method_group')
        if method_group in {'re', 'kd+re'} and parse_bool(row.get('re_requested')) is True \
                and parse_bool(row.get('re_active')) is False:
            continue
        experiment_name = str(row.get('experiment_name') or '')
        normalized = normalize_row(row)
        current = deduped.get(experiment_name)
        if current is None or row_priority(normalized) > row_priority(current):
            deduped[experiment_name] = normalized
    filtered = list(deduped.values())
    filtered.sort(key=lambda item: (
        CORE_METHOD_GROUPS.index(item['method_group']),
        str(item['probe_on']),
        -(item['best_mAP'] or -1.0),
        str(item['experiment_name']),
    ))
    return filtered


def filter_runtime_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if should_skip_row(row):
            continue
        output_dir = str(row.get('output_dir') or '')
        if 'work_dirs' not in output_dir:
            continue
        experiment_name = str(row.get('experiment_name') or '')
        normalized = normalize_runtime_row(row)
        current = deduped.get(experiment_name)
        if current is None or row_priority(normalized) > row_priority(current):
            deduped[experiment_name] = normalized
    filtered = list(deduped.values())
    filtered.sort(key=runtime_sort_key)
    return filtered


def write_csv(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: ('NA' if row.get(key) is None else row.get(key))
                for key in columns
            })


def format_cell(column: str, value: Any) -> str:
    if value is None:
        return 'NA'
    if column in {'best_mAP', 'final_mAP'}:
        return format_value(value, 4)
    if column in {'fps', 'latency_ms'}:
        return format_value(value, 2)
    if column in {'probe_on', 're_requested', 're_active', 'val_equals_test'}:
        parsed = parse_bool(value)
        return 'true' if parsed is True else 'false' if parsed is False else 'unknown'
    return str(value)


def write_markdown(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join(['---'] * len(columns)) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(
            format_cell(column, row.get(column)) for column in columns
        ) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    summary_rows = load_summary_rows(args.summary)
    rows = filter_rows(summary_rows)
    runtime_rows = filter_runtime_rows(summary_rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / 'table01_redet_main_ablation.csv'
    md_path = out_dir / 'table01_redet_main_ablation.md'
    runtime_csv_path = out_dir / 'table02_redet_runtime_aware_ablation.csv'
    runtime_md_path = out_dir / 'table02_redet_runtime_aware_ablation.md'

    write_csv(csv_path, rows, TABLE_COLUMNS)
    write_markdown(md_path, rows, TABLE_COLUMNS)
    write_csv(runtime_csv_path, runtime_rows, RUNTIME_TABLE_COLUMNS)
    write_markdown(runtime_md_path, runtime_rows, RUNTIME_TABLE_COLUMNS)

    print(
        f'Wrote {len(rows)} rows to {csv_path.resolve()} and {md_path.resolve()}; '
        f'wrote {len(runtime_rows)} rows to {runtime_csv_path.resolve()} and '
        f'{runtime_md_path.resolve()}')


if __name__ == '__main__':
    main()
