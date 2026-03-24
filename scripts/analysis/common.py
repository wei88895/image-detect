from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_METHOD_GROUPS = ['plain', 'decoupled', 'kd', 're', 'kd+re']
DEFAULT_BUILD_ROOTS = ['output_1', 'output_2', 'output_3', 'output_4', 'output_5', 'output_6']
SUMMARY_MARKERS = [
    'final_summary.json',
    'experiment_meta.json',
    'metrics_epoch.csv',
    'metrics_epoch.json',
    'metrics_best.json',
    'metrics_epoch100.json',
    'summary.md',
]
SUMMARY_GLOB_PATTERNS = [
    'summary*.md',
    'failure_analysis.md',
    'metrics_*best.json',
    'metrics_*epoch100.json',
]
PREFERRED_SUMMARY_FILES = (
    'summary.md',
    'summary_output_3.md',
    'failure_analysis.md',
)
SKIP_DIR_PARTS = {'analysis_best', 'analysis_epoch100', 'figures', 'summary_all'}
DEFAULT_KD_START = 5
DEFAULT_RE_START = 10


class WarningCollector:
    def __init__(self) -> None:
        self.messages: List[str] = []

    def add(self, context: str, message: str) -> None:
        self.messages.append(f'[{context}] {message}')

    def extend(self, messages: Iterable[str]) -> None:
        self.messages.extend(messages)

    def write(self, path: str | Path, append: bool = False) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = 'a' if append and path.exists() else 'w'
        with path.open(mode, encoding='utf-8') as file:
            if append and path.exists() and path.stat().st_size > 0:
                file.write('\n')
            for message in self.messages:
                file.write(message + '\n')


def to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def read_json(path: str | Path) -> Optional[Dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return None
    with path.open('r', encoding='utf-8') as file:
        return json.load(file)


def read_text(path: str | Path | None) -> Optional[str]:
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    return path.read_text(encoding='utf-8')


def write_json(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as file:
        json.dump(to_serializable(payload), file, indent=2, ensure_ascii=False)


def read_csv_rows(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open('r', encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def cell_to_text(value: Any) -> str:
    if value is None:
        return 'NA'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, float):
        return f'{value:.10g}'
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(to_serializable(value), ensure_ascii=False)
    return str(value)


def write_csv(path: str | Path, rows: List[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell_to_text(row.get(key)) for key in fieldnames})


def parse_bool(value: Any) -> Optional[bool]:
    if value in (True, 'True', 'true', '1', 1):
        return True
    if value in (False, 'False', 'false', '0', 0):
        return False
    return None


def parse_float(value: Any) -> Optional[float]:
    if value in (None, '', 'NA', 'None'):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_int(value: Any) -> Optional[int]:
    parsed = parse_float(value)
    if parsed is None:
        return None
    return int(parsed)


def parse_json_cell(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text in {'NA', 'None'}:
        return None
    if text[0] in '[{' and text[-1] in ']}':
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return value
    return value


def format_value(value: Any, decimals: int = 4) -> str:
    parsed = parse_float(value)
    if parsed is None:
        return 'NA'
    return f'{parsed:.{decimals}f}'


def slugify(value: str) -> str:
    value = re.sub(r'[^A-Za-z0-9._-]+', '_', value.strip())
    value = re.sub(r'_+', '_', value).strip('._')
    return value or 'record'


def relative_label(path: str | Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def discover_candidate_dirs(roots: Sequence[str | Path],
                            warnings: Optional[WarningCollector] = None
                            ) -> List[Path]:
    candidates: Set[Path] = set()

    def add_marker_parent(marker_path: Path) -> None:
        if any(part in SKIP_DIR_PARTS for part in marker_path.parts):
            return
        candidates.add(marker_path.parent)

    for root in roots:
        root_path = Path(root)
        if not root_path.is_absolute():
            root_path = REPO_ROOT / root_path
        if not root_path.exists():
            if warnings is not None:
                warnings.add('build', f'skip missing root: {root_path}')
            continue
        for marker in SUMMARY_MARKERS:
            for marker_path in root_path.rglob(marker):
                add_marker_parent(marker_path)
        for pattern in SUMMARY_GLOB_PATTERNS:
            for marker_path in root_path.rglob(pattern):
                add_marker_parent(marker_path)

    filtered: List[Path] = []
    for candidate in sorted(candidates):
        child_candidates = {
            candidate / other.relative_to(candidate).parts[0]
            for other in candidates
            if other != candidate and candidate in other.parents
        }
        if len(child_candidates) >= 2:
            if warnings is not None:
                warnings.add(
                    relative_label(candidate),
                    'skip aggregate package dir; child experiment dirs will be scanned instead')
            continue
        filtered.append(candidate)
    return filtered


def merge_non_null(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    for key, value in source.items():
        if value is not None:
            target[key] = value


def parse_legacy_summary(text: str) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    if not text:
        return payload

    best_patterns = [
        r'Ours best(?: checkpoint)?[^`]*`mAP=([0-9.]+)',
        r'Best result:\s*`mAP=([0-9.]+)',
        r'ReDet best.*`mAP=([0-9.]+)',
        r'Ours teacher best:\s*`mAP=([0-9.]+)',
    ]
    final_patterns = [
        r'Ours epoch100[^`]*`mAP=([0-9.]+)',
        r'Epoch100 result:\s*`mAP=([0-9.]+)',
        r'ReDet epoch100:\s*`mAP=([0-9.]+)',
        r'Ours teacher epoch100:\s*`mAP=([0-9.]+)',
    ]
    for pattern in best_patterns:
        match = re.search(pattern, text, re.I)
        if match:
            payload['best_mAP'] = float(match.group(1))
            break
    for pattern in final_patterns:
        match = re.search(pattern, text, re.I)
        if match:
            payload['final_mAP'] = float(match.group(1))
            break

    best_epoch_match = re.search(r'best checkpoint.*epoch[_ ](\d+)', text, re.I)
    if best_epoch_match:
        payload['best_epoch'] = int(best_epoch_match.group(1))
    else:
        best_epoch_match = re.search(r'ReDet best \(`epoch (\d+)`\)', text, re.I)
        if best_epoch_match:
            payload['best_epoch'] = int(best_epoch_match.group(1))

    final_epoch_match = re.search(r'Final checkpoint: .*epoch_(\d+)\.pth', text, re.I)
    if final_epoch_match:
        payload['final_epoch'] = int(final_epoch_match.group(1))

    fps_patterns = [
        r'Speed at best checkpoint: .*ReDet `([0-9.]+) FPS`',
        r'FPS=([0-9.]+)',
        r'Ours best: .*`FPS=([0-9.]+)`',
        r'Ours teacher best: .*`FPS=([0-9.]+)`',
    ]
    for pattern in fps_patterns:
        match = re.search(pattern, text, re.I)
        if match:
            payload['fps'] = float(match.group(1))
            break

    if 'validation during training and final test both read the same `test.txt`' in text:
        payload['val_equals_test_protocol'] = True
    elif re.search(r'val uses `(.+?)`; test uses `(.+?)`', text):
        split_match = re.search(r'val uses `(.+?)`; test uses `(.+?)`', text)
        payload['val_equals_test_protocol'] = split_match.group(1) == split_match.group(2)

    branch_match = re.search(r'Ours inference branch:\s*`([^`]+)`', text)
    if branch_match:
        payload['inference_branch'] = branch_match.group(1)

    probe_match = re.search(
        r'Baseline probe setting at test time:\s*`use_probe=(True|False)`', text)
    if probe_match:
        payload['baseline_probe_test'] = probe_match.group(1) == 'True'

    output_dir_match = re.search(r'Final artifacts were collected into `([^`]+)`', text)
    if output_dir_match:
        payload['legacy_output_package'] = output_dir_match.group(1)

    return payload


def parse_config_text(config_path: Optional[str | Path]) -> Dict[str, Any]:
    if not config_path:
        return {}
    config_path = Path(config_path)
    text = read_text(config_path)
    if not text:
        return {}

    payload: Dict[str, Any] = {}
    bool_patterns = {
        'use_teacher_student_decouple': [
            r'use_teacher_student_decouple\s*=\s*(True|False)',
            r'use_teacher_student_decouple=(True|False)',
        ],
        'use_kd': [
            r'use_kd\s*=\s*(True|False)',
            r'use_kd=(True|False)',
        ],
        'use_re': [
            r'use_re\s*=\s*(True|False)',
            r'use_re=(True|False)',
        ],
        'use_probe': [
            r'use_probe\s*=\s*(True|False)',
            r'probe_enabled\s*=\s*(True|False)',
            r'probe_enabled=(True|False)',
        ],
        'probe_detach_backbone': [
            r'probe_detach_backbone\s*=\s*(True|False)',
            r'probe_detach_backbone=(True|False)',
        ],
        'strict_re_semantics': [
            r'strict_re_semantics\s*=\s*(True|False)',
            r'strict_re_semantics=(True|False)',
        ],
    }
    for key, patterns in bool_patterns.items():
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                payload[key] = match.group(1) == 'True'
                break

    branch_match = re.search(r"inference_branch\s*=\s*'([^']+)'", text)
    if branch_match:
        payload['inference_branch'] = branch_match.group(1)

    gate_match = re.search(r"ratio_gate_mode\s*=\s*'([^']+)'", text)
    if gate_match:
        payload['ratio_gate_mode'] = gate_match.group(1)

    re_branch_match = re.search(r"re_target_branch\s*=\s*'([^']+)'", text)
    if re_branch_match:
        payload['re_target_branch'] = re_branch_match.group(1)

    benchmark_mode_match = re.search(r"benchmark_mode\s*=\s*'([^']+)'", text)
    if benchmark_mode_match:
        payload['benchmark_mode'] = benchmark_mode_match.group(1)

    type_match = re.search(r"type='([^']+)'", text)
    if type_match:
        payload['config_model_type'] = type_match.group(1)

    for key in ('kd_start_epoch', 'kd_stop_epoch', 're_start_epoch', 're_stop_epoch'):
        match = re.search(rf'{key}\s*=\s*(None|\d+)', text)
        if match:
            payload[key] = None if match.group(1) == 'None' else int(match.group(1))

    nested_patterns = {
        'kd_start_epoch': r'kd_cfg=dict\([^)]*start_epoch=(\d+)',
        'kd_stop_epoch': r'kd_cfg=dict\([^)]*stop_epoch=(None|\d+)',
        're_start_epoch': r're_consistency_cfg=dict\([^)]*start_epoch=(\d+)',
        're_stop_epoch': r're_consistency_cfg=dict\([^)]*stop_epoch=(None|\d+)',
    }
    for key, pattern in nested_patterns.items():
        if payload.get(key) is not None:
            continue
        match = re.search(pattern, text, re.S)
        if match:
            payload[key] = None if match.group(1) == 'None' else int(match.group(1))

    return payload


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and \
        math.isfinite(float(value))


def load_scalar_records(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open('r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _sum_matching(fields: Dict[str, float], prefixes: Tuple[str, ...]) -> Optional[float]:
    matched = [
        float(value) for key, value in fields.items()
        if any(key.startswith(prefix) for prefix in prefixes)
    ]
    if not matched:
        return None
    return float(sum(matched))


def _infer_detector_loss(fields: Dict[str, float]) -> Optional[float]:
    matched: List[float] = []
    for key, value in fields.items():
        if key == 'loss':
            continue
        if key.startswith(('loss_kd_', 'loss_probe_', 'loss_re_', 'loss_ratio_')):
            continue
        if key.startswith(('loss_student_', 'loss_teacher_')):
            matched.append(float(value))
            continue
        if key.startswith(('student_', 'teacher_')) and '.loss_' in key:
            matched.append(float(value))
            continue
        if key.startswith('loss_'):
            matched.append(float(value))
            continue
        if '.loss_' in key and not key.startswith(('probe_', 'teacher_')):
            matched.append(float(value))
    if not matched:
        return None
    return float(sum(matched))


def aggregate_epoch_metrics(records: Iterable[Dict[str, Any]],
                            val_equals_test: bool = False) -> List[Dict[str, Any]]:
    train_epoch_sums: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    train_epoch_counts: Dict[int, int] = defaultdict(int)
    train_epoch_last: Dict[int, Dict[str, Any]] = defaultdict(dict)
    eval_by_epoch: Dict[int, Dict[str, Any]] = {}

    for record in records:
        if any(str(key).endswith('/mAP') for key in record.keys()):
            epoch = int(record.get('epoch', record.get('step', 0)))
            if epoch <= 0:
                continue
            payload: Dict[str, Any] = {}
            for key, value in record.items():
                key_str = str(key)
                if key_str.endswith('/mAP'):
                    payload['val_mAP'] = float(value)
                elif key_str.endswith('/AP50'):
                    payload['val_AP50'] = float(value)
                elif _is_number(value):
                    payload[key_str] = float(value)
            eval_by_epoch[epoch] = payload
            continue

        metric_epoch = record.get('epoch')
        if metric_epoch is None or 'iter' not in record:
            continue
        epoch = int(metric_epoch)
        train_epoch_counts[epoch] += 1
        last_fields = train_epoch_last[epoch]
        for key, value in record.items():
            if _is_number(value):
                train_epoch_sums[epoch][key] += float(value)
                last_fields[key] = float(value)

    rows: List[Dict[str, Any]] = []
    all_epochs = sorted(set(train_epoch_counts.keys()) | set(eval_by_epoch.keys()))
    for epoch in all_epochs:
        count = train_epoch_counts.get(epoch, 0)
        mean_fields: Dict[str, float] = {}
        if count > 0:
            for key, value in train_epoch_sums[epoch].items():
                mean_fields[key] = value / count

        row: Dict[str, Any] = dict(
            epoch=epoch,
            num_iters=count,
            lr=train_epoch_last.get(epoch, {}).get('lr'),
            total_loss=mean_fields.get('loss'),
            detector_loss=_infer_detector_loss(mean_fields),
            kd_cls_loss=mean_fields.get('loss_kd_cls',
                                        mean_fields.get('loss_kd_rpn_cls')),
            kd_bbox_loss=mean_fields.get('loss_kd_bbox',
                                         mean_fields.get('loss_kd_rpn_bbox',
                                                         mean_fields.get('loss_kd_reg'))),
            kd_angle_loss=mean_fields.get('loss_kd_angle'),
            feature_distill_loss=mean_fields.get('loss_kd_feat'),
            re_loss=_sum_matching(mean_fields, ('loss_re_', )),
            re_loss_raw=mean_fields.get('re_loss_raw'),
            re_loss_pre_gate=mean_fields.get('re_loss_pre_gate'),
            re_loss_weighted=mean_fields.get('re_loss_weighted'),
            re_scale_unclamped=mean_fields.get('re_scale_unclamped'),
            re_loss_normalizer_value=mean_fields.get(
                're_loss_normalizer_value'),
            re_pseudo_instances_total=mean_fields.get(
                're_pseudo_instances_total'),
            re_pseudo_positive_images=mean_fields.get(
                're_pseudo_positive_images'),
            probe_loss=_sum_matching(mean_fields, ('loss_probe_', )),
            ratio_penalty=mean_fields.get('loss_ratio_pen'),
            ratio_weight=mean_fields.get('ratio_weight'),
            distill_ratio=mean_fields.get('distill_ratio'),
            kd_scale=mean_fields.get('kd_scale',
                                     mean_fields.get('distill_scale')),
            re_scale=mean_fields.get('re_scale'),
            avg_iter_time=mean_fields.get('time'),
            avg_data_time=mean_fields.get('data_time'),
            avg_grad_norm=mean_fields.get('grad_norm'))

        if epoch in eval_by_epoch:
            row.update(eval_by_epoch[epoch])
            if val_equals_test and row.get('val_mAP') is not None:
                row['test_mAP'] = row['val_mAP']
                row['test_AP50'] = row.get('val_AP50')
        rows.append(row)
    return rows


def find_latest_scalars_file(work_dir: str | Path) -> Optional[Path]:
    work_dir = Path(work_dir)
    candidates = list(work_dir.glob('*/vis_data/scalars.json'))
    candidates += list(work_dir.glob('vis_data/scalars.json'))
    candidates += list(work_dir.glob('scalars.json'))
    if not candidates:
        return None
    return sorted(candidates, key=lambda path: path.stat().st_mtime)[-1]


def load_epoch_rows_from_metrics_json(path: str | Path) -> List[Dict[str, Any]]:
    payload = read_json(path)
    if not payload:
        return []
    if 'epochs' in payload and isinstance(payload['epochs'], list):
        return payload['epochs']
    return []


def load_epoch_rows_from_metrics_csv(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            parsed: Dict[str, Any] = {}
            for key, value in row.items():
                if value in (None, '', 'NA'):
                    parsed[key] = None
                    continue
                if key in {'epoch', 'num_iters', 'step'}:
                    parsed[key] = parse_int(value)
                else:
                    float_value = parse_float(value)
                    parsed[key] = float_value if float_value is not None else value
            rows.append(parsed)
    return rows


def parse_dataset_splits(record: Dict[str, Any], summary_text: str) -> Dict[str, Any]:
    dataset_splits = record.get('dataset_splits')
    if isinstance(dataset_splits, dict):
        return dataset_splits

    if summary_text:
        split_match = re.search(
            r"Split files: train uses `([^`]+)`; val uses `([^`]+)`; test uses `([^`]+)`",
            summary_text)
        if split_match:
            return dict(
                train=dict(ann_file=split_match.group(1)),
                val=dict(ann_file=split_match.group(2)),
                test=dict(ann_file=split_match.group(3)))
    return {}


def resolve_summary_path(exp_dir: Path) -> Optional[Path]:
    for filename in PREFERRED_SUMMARY_FILES:
        candidate = exp_dir / filename
        if candidate.is_file():
            return candidate

    summary_candidates = sorted(path for path in exp_dir.glob('summary*.md') if path.is_file())
    if summary_candidates:
        return summary_candidates[0]

    analysis_candidates = sorted(
        path for path in exp_dir.glob('*analysis*.md') if path.is_file())
    if analysis_candidates:
        return analysis_candidates[0]
    return None


def load_metrics_payload_candidates(exp_dir: Path,
                                    suffix: str
                                    ) -> Tuple[Dict[str, Any], Optional[Path]]:
    candidate_names = [
        f'metrics_{suffix}.json',
        f'metrics_ours_{suffix}.json',
        f'metrics_baseline_{suffix}.json',
    ]
    for name in candidate_names:
        candidate = exp_dir / name
        payload = read_json(candidate)
        if payload is not None:
            return payload, candidate
    return {}, None


def infer_train_work_dir(exp_dir: Path,
                         record: Dict[str, Any],
                         metrics_payloads: Dict[str, Dict[str, Any]],
                         warnings: WarningCollector) -> Optional[Path]:
    candidates: List[Path] = []

    def add_candidate(value: Optional[str | Path]) -> None:
        if not value:
            return
        path = Path(value)
        if not path.is_absolute():
            path = REPO_ROOT / path
        candidates.append(path)

    for payload in metrics_payloads.values():
        if payload and payload.get('work_dir'):
            add_candidate(payload.get('work_dir'))

    add_candidate(record.get('work_dir'))
    add_candidate(record.get('output_dir'))

    for checkpoint_key in ('best_checkpoint', 'final_checkpoint', 'checkpoint'):
        checkpoint_path = record.get(checkpoint_key)
        if checkpoint_path:
            add_candidate(Path(checkpoint_path).parent)

    config_path = record.get('config_path')
    if config_path:
        config_parent = Path(config_path).parent
        if 'work_dirs' in config_parent.parts:
            add_candidate(config_parent)

    for key in ('experiment_name', 'method_name'):
        value = record.get(key)
        if value:
            add_candidate(REPO_ROOT / 'work_dirs' / str(value))

    add_candidate(exp_dir / 'train_100e')

    seen: Set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except FileNotFoundError:
            resolved = candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.exists() or not resolved.is_dir():
            continue
        if resolved.name.startswith('tmp_') or resolved.name.startswith('analysis_'):
            continue
        if find_latest_scalars_file(resolved) or (resolved / 'last_checkpoint').exists():
            return resolved

    warnings.add(relative_label(exp_dir),
                 'could not infer a training work_dir; epoch curves may be incomplete')
    return None


def infer_model_family(record: Dict[str, Any], summary_text: str = '') -> str:
    haystack = ' '.join(str(record.get(key, '')).lower() for key in (
        'experiment_name', 'method_name', 'config_path', 'config_model_type',
        'output_dir')) + ' ' + summary_text.lower()
    if 'redet' in haystack:
        return 'redet'
    if 'retinanet' in haystack:
        return 'retinanet'
    if 'redetselfdistillre' in haystack:
        return 'redet'
    return 'unknown'


def apply_flag_inference(record: Dict[str, Any], summary_text: str,
                         warnings: WarningCollector) -> None:
    lower = ' '.join(str(record.get(key, '')).lower() for key in (
        'experiment_name', 'method_name', 'config_path', 'output_dir'))
    if parse_bool(record.get('use_teacher_student_decouple')) is None:
        if any(token in lower for token in ('decouple', 'kdre', 'redet_ours', 'ours_100e')):
            record['use_teacher_student_decouple'] = True
        elif 'retinanet' in lower or 'teacher branch' in summary_text.lower():
            record['use_teacher_student_decouple'] = False
        elif 'plain' in lower:
            record['use_teacher_student_decouple'] = False

    if parse_bool(record.get('use_kd')) is None:
        if any(token in lower for token in (
                'kdre', 'decouple_kd', 'decoupled_kd', 'ours', 're_sd')):
            record['use_kd'] = True
        elif 'plain' in lower or 'decouple_re' in lower or 'decoupled_re' in lower:
            record['use_kd'] = False

    if parse_bool(record.get('use_re')) is None:
        if any(token in lower for token in (
                'kdre', 'decouple_re', 'decoupled_re', 'ours', 're_sd')):
            record['use_re'] = True
        elif 'plain' in lower or 'decouple_kd' in lower or 'decoupled_kd' in lower:
            record['use_re'] = False

    if parse_bool(record.get('use_probe')) is None:
        if 'probe0' in lower:
            record['use_probe'] = False
        elif 'probe1' in lower or 'c3probe' in lower or 'probe' in summary_text.lower():
            record['use_probe'] = True

    if not record.get('re_target_branch'):
        record['re_target_branch'] = 'probe'

    if parse_bool(record.get('re_requested')) is None:
        use_re = parse_bool(record.get('use_re'))
        if use_re is not None:
            record['re_requested'] = use_re

    use_re = parse_bool(record.get('use_re'))
    use_probe = parse_bool(record.get('use_probe'))
    re_requested = parse_bool(record.get('re_requested'))
    re_target_branch = str(record.get('re_target_branch') or 'probe').lower()
    if re_requested is False or use_re is False:
        record['re_active'] = False
        if not record.get('re_inactive_reason'):
            record['re_inactive_reason'] = 'not_requested'
    elif re_requested is True and re_target_branch == 'probe' and use_probe is False:
        record['re_active'] = False
        if not record.get('re_inactive_reason'):
            record['re_inactive_reason'] = 'probe_disabled'
    elif parse_bool(record.get('re_active')) is None and re_requested is True:
        record['re_active'] = True

    if not record.get('ratio_gate_mode'):
        if 'gatesimple' in lower:
            record['ratio_gate_mode'] = 'simple'
        elif 'gateoff' in lower:
            record['ratio_gate_mode'] = 'off'
        elif any(token in lower for token in ('gaussian', 'kdre', 'ours', 're_sd')):
            record['ratio_gate_mode'] = 'gaussian'

    if record.get('kd_start_epoch') is None and 'stop25' in lower:
        record['kd_start_epoch'] = DEFAULT_KD_START
    if record.get('re_start_epoch') is None and 'stop25' in lower:
        record['re_start_epoch'] = DEFAULT_RE_START
    if record.get('kd_stop_epoch') is None and 'stop25' in lower:
        record['kd_stop_epoch'] = 25
    if record.get('re_stop_epoch') is None and 'stop25' in lower:
        record['re_stop_epoch'] = 25

    if record.get('probe_on') is None:
        record['probe_on'] = parse_bool(record.get('use_probe'))

    if record.get('probe_on') is None:
        warnings.add(relative_label(record.get('output_dir', 'unknown')),
                     'probe_on unresolved; keeping as unknown')
    if not record.get('ratio_gate_mode'):
        warnings.add(relative_label(record.get('output_dir', 'unknown')),
                     'ratio_gate_mode unresolved; keeping as unknown')


def infer_method_group(record: Dict[str, Any]) -> str:
    family = str(record.get('model_family') or 'unknown')
    decouple = parse_bool(record.get('use_teacher_student_decouple'))
    use_kd = parse_bool(record.get('use_kd'))
    use_re = parse_bool(record.get('use_re'))
    if decouple is False and use_kd is False and use_re is False:
        return 'plain'
    if decouple is True and use_kd is False and use_re is False:
        return 'decoupled'
    if decouple is True and use_kd is True and use_re is False:
        return 'kd'
    if decouple is True and use_kd is False and use_re is True:
        return 're'
    if decouple is True and use_kd is True and use_re is True:
        return 'kd+re'
    if family == 'retinanet':
        if use_kd is True and use_re is True:
            return 'kd+re'
        if use_kd is True and use_re is False:
            return 'kd'
        if use_kd is False and use_re is True:
            return 're'
    return 'unknown'


def infer_speed_branch(record: Dict[str, Any], summary_text: str) -> str:
    branch = str(record.get('inference_branch') or '').strip().lower()
    if branch in {'teacher', 'student', 'probe'}:
        return branch
    if 'teacher branch' in summary_text.lower():
        return 'teacher'
    if 'student' in summary_text.lower() and 'inference branch' in summary_text.lower():
        return 'student'
    return 'unknown'


def infer_schedule_label(record: Dict[str, Any]) -> str:
    kd_start = parse_int(record.get('kd_start_epoch'))
    kd_stop = parse_int(record.get('kd_stop_epoch'))
    re_start = parse_int(record.get('re_start_epoch'))
    re_stop = parse_int(record.get('re_stop_epoch'))
    delayed = (kd_start not in (None, DEFAULT_KD_START)) or \
        (re_start not in (None, DEFAULT_RE_START))
    stop = (kd_stop is not None) or (re_stop is not None)
    if not delayed and not stop:
        return 'standard'
    if not delayed and kd_stop == 25 and re_stop == 25:
        return 'stop25'
    if delayed and kd_stop == 25 and re_stop == 25:
        return 'delayed+stop25'
    if delayed and not stop:
        return 'delayed'
    return f'custom_kd{kd_start}-{kd_stop}_re{re_start}-{re_stop}'


def build_short_label(record: Dict[str, Any]) -> str:
    group = record.get('method_group')
    family = record.get('model_family', 'unknown')
    probe = parse_bool(record.get('probe_on'))
    schedule = record.get('schedule_label')
    gate_mode = record.get('ratio_gate_mode')
    tokens: List[str] = []
    if family == 'redet':
        tokens.append('ReDet')
    elif family == 'retinanet':
        tokens.append('RetinaNet')
    else:
        tokens.append('Experiment')
    tokens.append(group if group in CORE_METHOD_GROUPS else str(record.get('experiment_name')))
    if probe is True:
        tokens.append('probe on')
    elif probe is False:
        tokens.append('probe off')
    if schedule and schedule != 'standard':
        tokens.append(schedule)
    if gate_mode and gate_mode != 'gaussian':
        tokens.append(f'gate {gate_mode}')
    re_requested = parse_bool(record.get('re_requested'))
    re_active = parse_bool(record.get('re_active'))
    re_target_branch = str(record.get('re_target_branch') or '').strip().lower()
    if re_requested and re_active is False:
        tokens.append('RE inactive')
    elif re_requested and re_active is True and re_target_branch:
        tokens.append(f'RE->{re_target_branch}')
    label = ' / '.join(tokens)
    return label if len(label) <= 56 else label[:53] + '...'


def select_speed_payload(exp_dir: Path,
                         record: Dict[str, Any],
                         warnings: WarningCollector
                         ) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    speed_candidates = [
        exp_dir / 'speed_best.json',
        exp_dir / 'speed.json',
        exp_dir / 'speed_epoch100.json',
        exp_dir / 'analysis_best' / 'speed.json',
        exp_dir / 'analysis_epoch100' / 'speed.json',
        exp_dir / 'analysis_100e' / 'speed.json',
        exp_dir / 'analysis_smoke' / 'speed.json',
    ]
    for candidate in speed_candidates:
        payload = read_json(candidate)
        if payload is None:
            continue
        if 'end_to_end' in payload or 'model_only' in payload:
            primary_mode = str(
                payload.get('primary_benchmark_mode')
                or payload.get('benchmark_mode')
                or ('end_to_end' if 'end_to_end' in payload else 'model_only'))
            selected = payload.get(primary_mode) or payload.get('end_to_end') \
                or payload.get('model_only')
            if selected:
                flattened = dict(payload)
                flattened.update(selected)
                if payload.get('end_to_end'):
                    flattened['end_to_end_fps'] = \
                        payload['end_to_end'].get('fps')
                    flattened['end_to_end_latency_ms'] = \
                        payload['end_to_end'].get('avg_latency_ms')
                if payload.get('model_only'):
                    flattened['model_only_fps'] = \
                        payload['model_only'].get('fps')
                    flattened['model_only_latency_ms'] = \
                        payload['model_only'].get('avg_latency_ms')
                target = 'best' if 'best' in candidate.name else 'final'
                if candidate.name == 'speed.json':
                    target = 'unknown'
                return flattened, target, candidate.name
        if 'fps' in payload:
            target = 'best' if 'best' in candidate.name else 'final'
            if candidate.name == 'speed.json':
                target = 'unknown'
            return payload, target, candidate.name
        if 'ours' in payload or 'baseline' in payload:
            variant = 'ours'
            if record.get('experiment_name') == 'baseline':
                variant = 'baseline'
            selected = payload.get(variant) or payload.get('ours') or payload.get('baseline')
            target = 'best' if 'best' in candidate.name else 'final'
            return selected, target, f'{candidate.name}:{variant}'
    warnings.add(relative_label(exp_dir), 'speed payload not found')
    return None, None, None


def infer_epoch_rows(exp_dir: Path,
                     train_work_dir: Optional[Path],
                     record: Dict[str, Any],
                     warnings: WarningCollector
                     ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    metrics_json = exp_dir / 'metrics_epoch.json'
    if metrics_json.is_file():
        rows = load_epoch_rows_from_metrics_json(metrics_json)
        if rows:
            return rows, str(metrics_json.resolve())

    metrics_csv = exp_dir / 'metrics_epoch.csv'
    if metrics_csv.is_file():
        rows = load_epoch_rows_from_metrics_csv(metrics_csv)
        if rows:
            return rows, str(metrics_csv.resolve())

    scalar_candidates: List[Path] = []
    if (exp_dir / 'train_100e' / 'scalars.json').is_file():
        scalar_candidates.append(exp_dir / 'train_100e' / 'scalars.json')
    if train_work_dir is not None:
        latest = find_latest_scalars_file(train_work_dir)
        if latest is not None:
            scalar_candidates.append(latest)
    latest_exp = find_latest_scalars_file(exp_dir)
    if latest_exp is not None:
        scalar_candidates.append(latest_exp)

    seen: Set[Path] = set()
    val_equals_test = parse_bool(record.get('val_equals_test_protocol')) or False
    for candidate in scalar_candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            rows = aggregate_epoch_metrics(
                load_scalar_records(resolved),
                val_equals_test=val_equals_test)
        except json.JSONDecodeError:
            warnings.add(relative_label(exp_dir), f'failed to parse scalar file: {resolved}')
            continue
        if rows:
            return rows, str(resolved)

    warnings.add(relative_label(exp_dir), 'epoch-level data not found')
    return [], None


def infer_vis_dirs(exp_dir: Path, train_work_dir: Optional[Path]) -> Dict[str, Optional[str]]:
    best_candidates = [
        exp_dir / 'analysis_best' / 'vis',
        exp_dir / 'analysis_100e' / 'vis',
        exp_dir / 'analysis_smoke' / 'vis',
        exp_dir / 'vis',
    ]
    final_candidates = [
        exp_dir / 'analysis_epoch100' / 'vis',
        exp_dir / 'analysis_100e' / 'vis',
        exp_dir / 'analysis_smoke' / 'vis',
        exp_dir / 'vis',
    ]
    if train_work_dir is not None:
        best_candidates.append(train_work_dir / 'vis')
        final_candidates.append(train_work_dir / 'vis')

    result: Dict[str, Optional[str]] = dict(best_vis_dir=None, final_vis_dir=None)
    for candidate in best_candidates:
        if candidate.is_dir():
            result['best_vis_dir'] = str(candidate.resolve())
            break
    for candidate in final_candidates:
        if candidate.is_dir():
            result['final_vis_dir'] = str(candidate.resolve())
            break
    return result


def extract_case_ids(vis_dir: Optional[str | Path]) -> List[str]:
    if not vis_dir:
        return []
    ids: List[str] = []
    for image_path in sorted(Path(vis_dir).glob('*.png')):
        match = re.search(r'_(\d+)\.png$', image_path.name)
        if match:
            ids.append(match.group(1))
    return ids


def first_true_iter(rows: List[Dict[str, Any]], predicate) -> Optional[int]:
    for row in rows:
        if predicate(row):
            return parse_int(row.get('global_iter')) or \
                parse_int(row.get('iter')) or \
                parse_int(row.get('epoch'))
    return None


def resolve_diagnostics_dir(exp_dir: Path,
                            train_work_dir: Optional[Path]) -> Optional[Path]:
    candidates: List[Path] = [exp_dir]
    if train_work_dir is not None and train_work_dir != exp_dir:
        candidates.append(train_work_dir)
    markers = (
        'gradient_diagnostics.csv',
        'gate_diagnostics.csv',
        'teacher_student_diagnostics.csv',
        'diagnostics_meta.json',
    )
    for candidate in candidates:
        if any((candidate / marker).is_file() for marker in markers):
            return candidate
    return None


def summarize_re_runtime(exp_dir: Path,
                         train_work_dir: Optional[Path],
                         record: Dict[str, Any]) -> Dict[str, Any]:
    diagnostics_dir = resolve_diagnostics_dir(exp_dir, train_work_dir)
    gradient_rows: List[Dict[str, Any]] = []
    gate_rows: List[Dict[str, Any]] = []
    if diagnostics_dir is not None:
        gradient_rows = read_csv_rows(diagnostics_dir / 'gradient_diagnostics.csv')
        gate_rows = read_csv_rows(diagnostics_dir / 'gate_diagnostics.csv')

    re_requested = parse_bool(record.get('re_requested'))
    re_active = parse_bool(record.get('re_active'))
    re_target_branch = str(record.get('re_target_branch') or '').strip().lower()
    re_inactive_reason = str(record.get('re_inactive_reason') or '').strip()

    if re_requested is not True:
        selected_branch = 'none'
        branch_selected = False
    elif re_active is False:
        selected_branch = 'none'
        branch_selected = False
    elif re_target_branch in {'probe', 'student'}:
        selected_branch = re_target_branch
        branch_selected = True
    else:
        selected_branch = 'unknown'
        branch_selected = None

    path_statuses = sorted({
        str(row.get('re_path_status')).strip()
        for row in gradient_rows
        if str(row.get('re_path_status') or '').strip()
    })
    observed_branch = None
    if any(status.startswith('computed_student') for status in path_statuses):
        observed_branch = 'student'
    elif any(status.startswith('computed_probe') for status in path_statuses):
        observed_branch = 'probe'

    branch_selected_observed = observed_branch is not None
    first_branch_selected_iter = first_true_iter(
        gradient_rows,
        lambda row: str(row.get('re_path_status') or '').startswith('computed_'))

    schedule_rows = gate_rows if gate_rows else gradient_rows

    def _schedule_active(row: Dict[str, Any]) -> bool:
        scheduled = parse_bool(row.get('re_schedule_active'))
        if scheduled is not None:
            return scheduled
        for key in ('re_scale_value', 're_scale_unclamped_value', 're_scale'):
            value = parse_float(row.get(key))
            if value is not None:
                return value > 0
        return False

    schedule_ever_active = None
    first_schedule_active_iter = None
    if schedule_rows:
        first_schedule_active_iter = first_true_iter(schedule_rows, _schedule_active)
        schedule_ever_active = first_schedule_active_iter is not None

    in_total_loss_ever = None
    first_in_total_loss_iter = None
    if gradient_rows:
        first_in_total_loss_iter = first_true_iter(
            gradient_rows,
            lambda row: parse_bool(row.get('re_in_total_loss')) is True)
        in_total_loss_ever = first_in_total_loss_iter is not None

    grad_nonzero_ever = None
    first_grad_nonzero_iter = None
    if gradient_rows:
        first_grad_nonzero_iter = first_true_iter(
            gradient_rows,
            lambda row: (parse_float(row.get('g_re_norm')) or 0.0) > 1e-12)
        grad_nonzero_ever = first_grad_nonzero_iter is not None

    if re_requested is not True:
        runtime_state = 'not_requested'
    elif branch_selected is not True:
        runtime_state = f'inactive_{re_inactive_reason}' \
            if re_inactive_reason else 'inactive_not_selected'
    elif not gradient_rows and not gate_rows:
        runtime_state = 'branch_selected_no_diagnostics'
    elif branch_selected_observed is not True:
        runtime_state = 'branch_selected_not_observed'
    elif schedule_ever_active is not True:
        runtime_state = 'branch_selected_schedule_off'
    elif in_total_loss_ever is not True:
        runtime_state = 'schedule_active_not_in_total_loss'
    elif grad_nonzero_ever is not True:
        runtime_state = 'in_total_loss_zero_grad'
    else:
        runtime_state = 'effective_in_total_loss'

    return dict(
        re_runtime_selected_branch=selected_branch,
        re_runtime_branch_selected=branch_selected,
        re_runtime_observed_branch=observed_branch,
        re_runtime_branch_selected_observed=branch_selected_observed,
        re_runtime_state=runtime_state,
        re_runtime_schedule_ever_active=schedule_ever_active,
        re_runtime_in_total_loss_ever=in_total_loss_ever,
        re_runtime_grad_nonzero_ever=grad_nonzero_ever,
        re_runtime_first_branch_selected_iter=first_branch_selected_iter,
        re_runtime_first_schedule_active_iter=first_schedule_active_iter,
        re_runtime_first_in_total_loss_iter=first_in_total_loss_iter,
        re_runtime_first_grad_nonzero_iter=first_grad_nonzero_iter,
        re_runtime_path_statuses=path_statuses,
        re_runtime_diagnostics_rows=len(gradient_rows),
        re_runtime_diagnostics_source=str(diagnostics_dir.resolve())
        if diagnostics_dir is not None else None)


def collect_record(exp_dir: Path,
                   out_dir: Path,
                   warnings: WarningCollector) -> Dict[str, Any]:
    record: Dict[str, Any] = dict(
        record_id=slugify(relative_label(exp_dir)),
        output_dir=str(exp_dir.resolve()),
        experiment_name=exp_dir.name,
        method_name=exp_dir.name,
        config_path=None,
        use_teacher_student_decouple=None,
        use_kd=None,
        use_re=None,
        use_probe=None,
        probe_on=None,
        ratio_gate_mode=None,
        kd_start_epoch=None,
        kd_stop_epoch=None,
        re_start_epoch=None,
        re_stop_epoch=None,
        best_epoch=None,
        best_mAP=None,
        final_epoch=None,
        final_mAP=None,
        final_epoch_mAP=None,
        fps=None,
        latency_ms=None,
        speed_branch='unknown',
        speed_source='unknown',
        speed_target='unknown',
        seed=None,
        val_equals_test_protocol=None,
        model_family='unknown',
        method_group='unknown',
        schedule_label='unknown',
    )

    summary_path = resolve_summary_path(exp_dir)
    summary_text = read_text(summary_path) or ''
    meta = read_json(exp_dir / 'experiment_meta.json') or {}
    final_summary = read_json(exp_dir / 'final_summary.json') or {}
    metrics_best, metrics_best_path = load_metrics_payload_candidates(exp_dir, 'best')
    metrics_epoch100, metrics_epoch100_path = load_metrics_payload_candidates(exp_dir, 'epoch100')
    legacy = parse_legacy_summary(summary_text)

    if summary_path is not None:
        record['summary_path'] = str(summary_path.resolve())
    if metrics_best_path is not None:
        record['metrics_best_path'] = str(metrics_best_path.resolve())
    if metrics_epoch100_path is not None:
        record['metrics_epoch100_path'] = str(metrics_epoch100_path.resolve())

    merge_non_null(record, meta)
    merge_non_null(record, final_summary)
    if isinstance(final_summary.get('re_runtime_summary'), dict):
        merge_non_null(record, final_summary['re_runtime_summary'])
    merge_non_null(record, legacy)

    metrics_payloads = dict(metrics_best=metrics_best, metrics_epoch100=metrics_epoch100)
    if metrics_best:
        record['config_path'] = record.get('config_path') or metrics_best.get('config')
        record['checkpoint'] = metrics_best.get('checkpoint')
        record['best_mAP'] = record.get('best_mAP') or \
            metrics_best.get('metrics', {}).get('dota/mAP')
        record['best_AP50'] = metrics_best.get('metrics', {}).get('dota/AP50')
        record['params_m'] = metrics_best.get('params_m')
    if metrics_epoch100:
        record['config_path'] = record.get('config_path') or metrics_epoch100.get('config')
        record['final_mAP'] = record.get('final_mAP') or \
            metrics_epoch100.get('metrics', {}).get('dota/mAP')
        record['final_AP50'] = metrics_epoch100.get('metrics', {}).get('dota/AP50')

    if not record.get('config_path'):
        config_candidates = sorted(exp_dir.glob('*.py'))
        if not config_candidates and (exp_dir / 'configs').is_dir():
            config_candidates = sorted((exp_dir / 'configs').glob('*.py'))
        if config_candidates:
            record['config_path'] = str(config_candidates[-1].resolve())

    config_flags = parse_config_text(record.get('config_path'))
    merge_non_null(record, config_flags)

    train_work_dir = infer_train_work_dir(exp_dir, record, metrics_payloads, warnings)
    if train_work_dir is not None:
        record['train_work_dir'] = str(train_work_dir.resolve())
        if not record.get('config_path'):
            config_candidates = sorted(train_work_dir.glob('*.py'))
            if config_candidates:
                record['config_path'] = str(config_candidates[-1].resolve())
                merge_non_null(record, parse_config_text(record['config_path']))

    dataset_splits = parse_dataset_splits(record, summary_text)
    if dataset_splits:
        record['dataset_splits'] = dataset_splits
        val_ann = dataset_splits.get('val', {}).get('ann_file')
        test_ann = dataset_splits.get('test', {}).get('ann_file')
        if val_ann and test_ann and record.get('val_equals_test_protocol') is None:
            record['val_equals_test_protocol'] = val_ann == test_ann

    apply_flag_inference(record, summary_text, warnings)
    merge_non_null(record, summarize_re_runtime(exp_dir, train_work_dir, record))
    record['model_family'] = infer_model_family(record, summary_text)
    record['method_group'] = infer_method_group(record)
    record['schedule_label'] = infer_schedule_label(record)
    record['speed_branch'] = infer_speed_branch(record, summary_text)

    speed_payload, speed_target, speed_source = select_speed_payload(exp_dir, record, warnings)
    if speed_payload:
        record['speed'] = speed_payload
        record['fps'] = speed_payload.get('fps')
        record['latency_ms'] = speed_payload.get('avg_latency_ms')
        record['benchmark_mode'] = speed_payload.get(
            'benchmark_mode', speed_payload.get('primary_benchmark_mode'))
        record['end_to_end_fps'] = speed_payload.get('end_to_end_fps')
        record['end_to_end_latency_ms'] = speed_payload.get(
            'end_to_end_latency_ms')
        record['model_only_fps'] = speed_payload.get('model_only_fps')
        record['model_only_latency_ms'] = speed_payload.get(
            'model_only_latency_ms')
        record['speed_source'] = speed_source
        record['speed_target'] = speed_target

    epoch_rows, epoch_source = infer_epoch_rows(exp_dir, train_work_dir, record, warnings)
    if epoch_rows:
        cache_dir = out_dir / 'epoch_cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_json = cache_dir / f"{record['record_id']}.json"
        cache_csv = cache_dir / f"{record['record_id']}.csv"
        write_json(cache_json, dict(
            record_id=record['record_id'],
            source_path=epoch_source,
            epochs=epoch_rows))
        write_csv(cache_csv, epoch_rows)
        record['epoch_data_path'] = str(cache_json.resolve())
        record['epoch_data_csv_path'] = str(cache_csv.resolve())
        if record.get('best_mAP') is None:
            scored = [row for row in epoch_rows if parse_float(row.get('val_mAP')) is not None]
            if scored:
                best_row = max(scored, key=lambda row: parse_float(row.get('val_mAP')) or -1.0)
                record['best_mAP'] = best_row.get('val_mAP')
                record['best_epoch'] = best_row.get('epoch')
        if record.get('final_mAP') is None:
            scored = [row for row in epoch_rows if parse_float(row.get('val_mAP')) is not None]
            if scored:
                final_row = max(scored, key=lambda row: parse_int(row.get('epoch')) or -1)
                record['final_mAP'] = final_row.get('val_mAP')
                record['final_epoch'] = final_row.get('epoch')

    if record.get('final_mAP') is None and record.get('final_epoch_mAP') is not None:
        record['final_mAP'] = record.get('final_epoch_mAP')

    vis_dirs = infer_vis_dirs(exp_dir, train_work_dir)
    record.update(vis_dirs)
    record['qualitative_case_ids'] = extract_case_ids(record.get('best_vis_dir'))

    if record.get('best_mAP') is None:
        warnings.add(relative_label(exp_dir), 'best_mAP missing after all fallbacks')
    if record.get('method_group') == 'unknown':
        warnings.add(relative_label(exp_dir), 'method_group unresolved; keeping as unknown')

    record['short_label'] = build_short_label(record)
    record['method_signature'] = '|'.join([
        str(record.get('model_family')),
        str(record.get('method_group')),
        str(record.get('probe_on')),
        str(record.get('ratio_gate_mode')),
        str(record.get('kd_start_epoch')),
        str(record.get('kd_stop_epoch')),
        str(record.get('re_start_epoch')),
        str(record.get('re_stop_epoch')),
    ])
    return record


def load_summary_rows(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == '.json':
        payload = read_json(path)
        if payload and isinstance(payload.get('records'), list):
            return payload['records']
        return []

    rows: List[Dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            parsed: Dict[str, Any] = {}
            for key, value in row.items():
                maybe_json = parse_json_cell(value)
                if isinstance(maybe_json, (dict, list)):
                    parsed[key] = maybe_json
                elif key.endswith(('_epoch', '_start', '_stop', '_count')) or \
                        key in {'seed', 'num_cases', 're_runtime_diagnostics_rows',
                                're_runtime_first_branch_selected_iter',
                                're_runtime_first_schedule_active_iter',
                                're_runtime_first_in_total_loss_iter',
                                're_runtime_first_grad_nonzero_iter'}:
                    parsed[key] = parse_int(value)
                elif key in {'best_mAP', 'final_mAP', 'final_epoch_mAP', 'fps',
                             'latency_ms', 'params_m', 'best_AP50', 'final_AP50'} or \
                        key.endswith(('_ms', '_weight')):
                    parsed[key] = parse_float(value)
                elif key in {'use_teacher_student_decouple', 'use_kd', 'use_re',
                             'use_probe', 'probe_on', 'val_equals_test_protocol',
                             're_runtime_branch_selected',
                             're_runtime_branch_selected_observed',
                             're_runtime_schedule_ever_active',
                             're_runtime_in_total_loss_ever',
                             're_runtime_grad_nonzero_ever'}:
                    parsed[key] = parse_bool(value)
                else:
                    parsed[key] = None if value in ('NA', '', None) else value
            rows.append(parsed)
    return rows


def group_rows_by_signature(rows: Iterable[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get('method_signature') or row.get('record_id'))].append(row)
    return grouped


def compute_mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(mean(values)), float(pstdev(values))


def build_plot_dataset(roots: Sequence[str | Path],
                       out_dir: str | Path
                       ) -> Tuple[List[Dict[str, Any]], List[str], Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings = WarningCollector()
    rows = [
        collect_record(path, out_dir, warnings)
        for path in discover_candidate_dirs(roots, warnings)
    ]
    rows = sorted(rows, key=lambda row: (
        str(row.get('model_family')),
        str(row.get('method_group')),
        str(row.get('short_label')),
        str(row.get('output_dir')),
    ))
    label_map = {
        row.get('experiment_name'): row.get('short_label')
        for row in rows if row.get('experiment_name')
    }
    csv_path = out_dir / 'plot_ready_summary.csv'
    json_path = out_dir / 'plot_ready_summary.json'
    warnings_path = out_dir / 'plotting_warnings.txt'
    write_csv(csv_path, rows)
    write_json(json_path, dict(
        roots=[str(Path(root)) for root in roots],
        records=rows,
        label_map=label_map,
        warnings=warnings.messages))
    warnings.write(warnings_path)
    return rows, warnings.messages, csv_path, json_path
