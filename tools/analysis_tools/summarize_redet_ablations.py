import argparse
import csv
import json
import os.path as osp
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(__file__), '..', '..')))


def parse_args():
    parser = argparse.ArgumentParser(
        description='Scan experiment roots and build an ablation summary table.')
    parser.add_argument(
        '--roots',
        nargs='+',
        required=True,
        help='Root directories to scan, e.g. work_dirs output_4.')
    parser.add_argument(
        '--out-dir',
        required=True,
        help='Directory that will receive ablation_summary.csv/md.')
    return parser.parse_args()


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with path.open('r', encoding='utf-8') as file:
        return json.load(file)


def load_text(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    return path.read_text(encoding='utf-8')


def collect_candidate_dirs(roots: List[str]) -> List[Path]:
    candidates: Set[Path] = set()
    markers = [
        'final_summary.json', 'experiment_meta.json', 'metrics_epoch.json',
        'metrics_best.json', 'summary.md'
    ]
    for root in roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for marker in markers:
            for path in root_path.rglob(marker):
                candidates.add(path.parent)
    return sorted(candidates)


def parse_legacy_summary(text: str) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    if text is None:
        return payload

    best_patterns = [
        r'Best result:\s*`mAP=([0-9.]+)`',
        r'Ours best:\s*`mAP=([0-9.]+)`',
        r'Ours teacher best:\s*`mAP=([0-9.]+)`',
        r'Best result:\s*`mAP=([0-9.]+),\s*AP50=',
    ]
    for pattern in best_patterns:
        match = re.search(pattern, text)
        if match:
            payload['best_mAP'] = float(match.group(1))
            break

    final_patterns = [
        r'Epoch100 result:\s*`mAP=([0-9.]+)`',
        r'Ours epoch100:\s*`mAP=([0-9.]+)`',
        r'Ours teacher epoch100:\s*`mAP=([0-9.]+)`',
        r'Epoch100 result:\s*`mAP=([0-9.]+),\s*AP50=',
    ]
    for pattern in final_patterns:
        match = re.search(pattern, text)
        if match:
            payload['final_mAP'] = float(match.group(1))
            break

    best_epoch = re.search(r'best checkpoint.*epoch[_ ](\d+)', text, re.I)
    if best_epoch:
        payload['best_epoch'] = int(best_epoch.group(1))
    else:
        best_epoch = re.search(r'Final best:\s*`epoch (\d+) ->', text, re.I)
        if best_epoch:
            payload['best_epoch'] = int(best_epoch.group(1))

    fps = re.search(r'FPS=([0-9.]+)', text)
    if fps:
        payload['fps'] = float(fps.group(1))
    return payload


def infer_flags(record: Dict[str, Any]) -> Dict[str, Any]:
    name = str(record.get('method_name') or record.get('experiment_name')
               or record.get('output_dir', ''))
    config_path = str(record.get('config_path') or '')
    lower = f'{name} {config_path}'.lower()

    if record.get('use_teacher_student_decouple') is None:
        if 'plain' in lower and 'probe1' not in lower:
            record['use_teacher_student_decouple'] = False
        elif any(token in lower for token in ('decouple', 'kdre', 'ours')):
            record['use_teacher_student_decouple'] = True

    if record.get('use_kd') is None:
        if any(token in lower for token in (
                'kdre', '_kd_', 'decouple_kd', 'decoupled_kd', 'ours')):
            record['use_kd'] = True
        elif 'plain' in lower or 'decouple_re' in lower or 'decoupled_re' in lower \
                or 'decouple_probe' in lower or 'decoupled_probe' in lower:
            record['use_kd'] = False

    if record.get('use_re') is None:
        if any(token in lower for token in (
                'kdre', 'decouple_re', 'decoupled_re', 'ours')):
            record['use_re'] = True
        elif 'plain' in lower or 'decouple_kd' in lower or 'decoupled_kd' in lower \
                or 'decouple_probe' in lower or 'decoupled_probe' in lower:
            record['use_re'] = False

    if record.get('use_probe') is None:
        if 'probe1' in lower or 'ours' in lower:
            record['use_probe'] = True
        elif 'probe0' in lower:
            record['use_probe'] = False

    if not record.get('re_target_branch'):
        record['re_target_branch'] = 'probe'

    if record.get('re_requested') is None:
        record['re_requested'] = record.get('use_re')

    if record.get('re_active') is None:
        if record.get('use_re') is False:
            record['re_active'] = False
        elif record.get('use_re') and record.get('re_target_branch') == 'probe' \
                and record.get('use_probe') is False:
            record['re_active'] = False
            record.setdefault('re_inactive_reason', 'probe_disabled')
        elif record.get('use_re') is True:
            record['re_active'] = True

    if not record.get('ratio_gate_mode'):
        if 'gatesimple' in lower:
            record['ratio_gate_mode'] = 'simple'
        elif 'gateoff' in lower or 'plain' in lower or 'decouple_probe' in lower \
                or 'decoupled_probe' in lower:
            record['ratio_gate_mode'] = 'off'
        else:
            record['ratio_gate_mode'] = 'gaussian'
    return record


def collect_record(exp_dir: Path) -> Dict[str, Any]:
    record: Dict[str, Any] = dict(
        output_dir=str(exp_dir.resolve()),
        method_name=exp_dir.name,
        experiment_name=exp_dir.name,
        config_path=None,
        use_teacher_student_decouple=None,
        use_kd=None,
        use_re=None,
        use_probe=None,
        ratio_gate_mode=None,
        kd_start_epoch=None,
        kd_stop_epoch=None,
        re_start_epoch=None,
        re_stop_epoch=None,
        best_epoch=None,
        best_mAP=None,
        final_mAP=None,
        fps=None,
        benchmark_mode=None,
        end_to_end_fps=None,
        model_only_fps=None,
        metrics_epoch_path=None,
    )

    meta = load_json(exp_dir / 'experiment_meta.json') or {}
    summary = load_json(exp_dir / 'final_summary.json') or {}
    record.update(meta)
    record.update(summary)

    metrics_epoch = load_json(exp_dir / 'metrics_epoch.json')
    if metrics_epoch is not None:
        if 'epochs' in metrics_epoch:
            rows = metrics_epoch['epochs']
            record['metrics_epoch_path'] = str((exp_dir / 'metrics_epoch.json').resolve())
            map_rows = [row for row in rows if row.get('val_mAP') is not None]
            if map_rows and record.get('best_mAP') is None:
                best_row = max(map_rows, key=lambda row: row['val_mAP'])
                record['best_mAP'] = best_row['val_mAP']
                record['best_epoch'] = best_row['epoch']
            if map_rows and record.get('final_mAP') is None:
                final_row = max(map_rows, key=lambda row: row['epoch'])
                record['final_mAP'] = final_row['val_mAP']
        elif 'metrics' in metrics_epoch and record.get('final_mAP') is None:
            record['final_mAP'] = metrics_epoch['metrics'].get('dota/mAP')

    metrics_best = load_json(exp_dir / 'metrics_best.json')
    if metrics_best is not None:
        record['config_path'] = record.get('config_path') or metrics_best.get('config')
        if record.get('best_mAP') is None:
            record['best_mAP'] = metrics_best.get('metrics', {}).get('dota/mAP')

    metrics_epoch_eval = load_json(exp_dir / 'metrics_epoch100.json') or \
        load_json(exp_dir / 'metrics_epoch.json')
    if metrics_epoch_eval is not None and 'metrics' in metrics_epoch_eval and \
            record.get('final_mAP') is None:
        record['final_mAP'] = metrics_epoch_eval.get('metrics', {}).get('dota/mAP')

    speed_payload = load_json(exp_dir / 'speed.json')
    if speed_payload is None:
        speed_payload = load_json(exp_dir / 'speed_best.json')
    if speed_payload is not None:
        if 'end_to_end' in speed_payload or 'model_only' in speed_payload:
            primary_mode = str(
                speed_payload.get('primary_benchmark_mode')
                or speed_payload.get('benchmark_mode')
                or ('end_to_end' if 'end_to_end' in speed_payload else 'model_only'))
            selected = speed_payload.get(primary_mode) or speed_payload.get(
                'end_to_end') or speed_payload.get('model_only')
            record['benchmark_mode'] = speed_payload.get(
                'benchmark_mode', primary_mode)
            if speed_payload.get('end_to_end'):
                record['end_to_end_fps'] = speed_payload['end_to_end'].get('fps')
            if speed_payload.get('model_only'):
                record['model_only_fps'] = speed_payload['model_only'].get('fps')
            if selected and 'fps' in selected:
                record['fps'] = selected.get('fps')
        if 'fps' in speed_payload:
            record['fps'] = speed_payload.get('fps')
        elif 'ours' in speed_payload:
            record['fps'] = speed_payload['ours'].get('fps')

    summary_text = load_text(exp_dir / 'summary.md')
    if summary_text:
        legacy = parse_legacy_summary(summary_text)
        for key, value in legacy.items():
            if record.get(key) is None:
                record[key] = value

    record = infer_flags(record)
    record['redet_plain'] = (record.get('use_teacher_student_decouple') is False and
                             record.get('use_kd') is False and
                             record.get('use_re') is False)
    record['decoupled'] = record.get('use_teacher_student_decouple')
    record['kd'] = record.get('use_kd')
    record['re'] = record.get('use_re')
    record['probe'] = record.get('use_probe')
    record['gate_mode'] = record.get('ratio_gate_mode')
    record['kd_start'] = record.get('kd_start_epoch')
    record['kd_stop'] = record.get('kd_stop_epoch')
    record['re_start'] = record.get('re_start_epoch')
    record['re_stop'] = record.get('re_stop_epoch')
    return record


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(path: Path, rows: List[Dict[str, Any]]) -> None:
    columns = [
        'method_name', 'redet_plain', 'decoupled', 'kd', 're', 'probe',
        'gate_mode', 'kd_start', 'kd_stop', 're_start', 're_stop',
        'best_mAP', 'final_mAP', 'best_epoch', 'fps', 'output_dir', 'config_path'
    ]
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join(['---'] * len(columns)) + ' |'
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column)
            values.append('' if value is None else str(value))
        lines.append('| ' + ' | '.join(values) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [collect_record(path) for path in collect_candidate_dirs(args.roots)]
    rows = sorted(rows, key=lambda row: (str(row.get('method_name')), str(row.get('output_dir'))))

    csv_path = out_dir / 'ablation_summary.csv'
    md_path = out_dir / 'ablation_summary.md'
    write_csv(csv_path, rows)
    write_markdown(md_path, rows)

    print(f'Summary written to {csv_path.resolve()} and {md_path.resolve()}')


if __name__ == '__main__':
    main()
