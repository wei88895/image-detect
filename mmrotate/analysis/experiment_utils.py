# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from mmengine.config import Config


def to_serializable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, 'item'):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as file:
        json.dump(to_serializable(payload), file, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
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
            writer.writerow({key: to_serializable(row.get(key)) for key in fieldnames})


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with path.open('r', encoding='utf-8') as file:
        return json.load(file)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and \
        math.isfinite(float(value))


def find_latest_scalars_file(work_dir: str | Path) -> Optional[Path]:
    work_dir = Path(work_dir)
    candidates = list(work_dir.glob('*/vis_data/scalars.json'))
    candidates += list(work_dir.glob('vis_data/scalars.json'))
    if not candidates:
        return None
    return sorted(candidates, key=lambda path: path.stat().st_mtime)[-1]


def find_all_scalars_files(work_dir: str | Path) -> List[Path]:
    work_dir = Path(work_dir)
    candidates = list(work_dir.glob('*/vis_data/scalars.json'))
    candidates += list(work_dir.glob('vis_data/scalars.json'))
    seen = {}
    for path in candidates:
        seen[str(path.resolve())] = path
    return sorted(seen.values(), key=lambda path: path.stat().st_mtime)


def find_config_file(work_dir: str | Path) -> Optional[Path]:
    work_dir = Path(work_dir)
    root_candidates = [
        path for path in work_dir.glob('*.py')
        if path.name != '__init__.py'
    ]
    if root_candidates:
        return sorted(root_candidates, key=lambda path: path.stat().st_mtime)[-1]

    vis_candidates = list(work_dir.glob('*/vis_data/config.py'))
    if vis_candidates:
        return sorted(vis_candidates, key=lambda path: path.stat().st_mtime)[-1]
    return None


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
    matched = []
    for key, value in fields.items():
        if key in ('loss', ):
            continue
        if key.startswith(('loss_kd_', 'loss_probe_', 'loss_re_', 'loss_ratio_')):
            continue
        if key.startswith('loss_student_'):
            matched.append(float(value))
            continue
        if key.startswith('student_') and '.loss_' in key:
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
    val_by_epoch: Dict[int, Dict[str, Any]] = {}

    for record in records:
        metric_epoch = record.get('epoch')
        if any(str(key).endswith('/mAP') for key in record.keys()):
            epoch = int(record.get('epoch', record.get('step', 0)))
            if epoch <= 0:
                continue
            payload = {}
            for key, value in record.items():
                if str(key).endswith('/mAP'):
                    payload['val_mAP'] = float(value)
                elif str(key).endswith('/AP50'):
                    payload['val_AP50'] = float(value)
                elif _is_number(value):
                    payload[key] = float(value)
            val_by_epoch[epoch] = payload
            continue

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
    all_epochs = sorted(set(train_epoch_counts.keys()) | set(val_by_epoch.keys()))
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
            coupling_pa_loss=mean_fields.get('loss_coupling_pa'),
            coupling_ap_loss=mean_fields.get('loss_coupling_ap'),
            coupling_cons_loss=mean_fields.get('loss_coupling_cons'),
            coupling_loss=_sum_matching(mean_fields, ('loss_coupling_', )),
            coupling_loss_raw=mean_fields.get('coupling_loss_raw'),
            coupling_loss_pre_gate=mean_fields.get('coupling_loss_pre_gate'),
            coupling_loss_weighted=mean_fields.get('coupling_loss_weighted'),
            coupling_scale_unclamped=mean_fields.get(
                'coupling_scale_unclamped'),
            coupling_scale=mean_fields.get('coupling_scale'),
            coupling_samples=mean_fields.get('coupling_samples'),
            coupling_gate_mean=mean_fields.get('coupling_gate_mean'),
            coupling_gate_min=mean_fields.get('coupling_gate_min'),
            coupling_omega_mean=mean_fields.get('coupling_omega_mean'),
            coupling_aspect_ratio_mean=mean_fields.get(
                'coupling_aspect_ratio_mean'),
            probe_loss=_sum_matching(mean_fields, ('loss_probe_', )),
            ratio_penalty=mean_fields.get('loss_ratio_pen'),
            ratio_weight=mean_fields.get('ratio_weight'),
            distill_ratio=mean_fields.get('distill_ratio'),
            kd_scale=mean_fields.get('kd_scale'),
            re_scale=mean_fields.get('re_scale'),
            avg_iter_time=mean_fields.get('time'),
            avg_data_time=mean_fields.get('data_time'),
            avg_grad_norm=mean_fields.get('grad_norm'))

        if epoch in val_by_epoch:
            row.update(val_by_epoch[epoch])
            if val_equals_test and row.get('val_mAP') is not None:
                row['test_mAP'] = row['val_mAP']
                row['test_AP50'] = row.get('val_AP50')
        rows.append(row)

    return rows


def _describe_dataset_split(dataset_cfg: Dict[str, Any]) -> Dict[str, Any]:
    dataset_cfg = deepcopy(dataset_cfg)
    if 'dataset' in dataset_cfg:
        dataset_cfg = dataset_cfg['dataset']
    return dict(
        dataset_type=dataset_cfg.get('type'),
        data_root=dataset_cfg.get('data_root'),
        ann_file=dataset_cfg.get('ann_file'),
        data_prefix=dataset_cfg.get('data_prefix'),
        classwise=dataset_cfg.get('classwise'),
        metainfo=dataset_cfg.get('metainfo'))


def _first_nested_value(obj: Any, target_keys: Tuple[str, ...]) -> Any:
    if isinstance(obj, dict):
        for key in target_keys:
            if key in obj and obj[key] is not None:
                return obj[key]
        for value in obj.values():
            found = _first_nested_value(value, target_keys)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found = _first_nested_value(item, target_keys)
            if found is not None:
                return found
    return None


def _pipeline_steps(dataset_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    dataset_cfg = deepcopy(dataset_cfg)
    if 'dataset' in dataset_cfg:
        dataset_cfg = dataset_cfg['dataset']
    pipeline = dataset_cfg.get('pipeline', []) or []
    return [step for step in pipeline if isinstance(step, dict)]


def _extract_dataset_classes(dataset_cfg: Dict[str, Any]) -> Optional[List[str]]:
    dataset_cfg = deepcopy(dataset_cfg)
    if 'dataset' in dataset_cfg:
        dataset_cfg = dataset_cfg['dataset']
    classes = dataset_cfg.get('metainfo', {}).get('classes')
    dataset_type = dataset_cfg.get('type')
    classwise = dataset_cfg.get('classwise', False)
    if classes is None and dataset_type is not None:
        try:
            from mmrotate.registry import DATASETS
            dataset_cls = DATASETS.get(dataset_type)
            classes = getattr(dataset_cls, 'METAINFO', {}).get('classes')
        except Exception:
            classes = None
    if classes is None:
        return None
    classes = list(classes)
    if dataset_type == 'HRSCDataset' and not classwise and classes:
        return ['ship']
    return [str(item) for item in classes]


def _infer_dataset_protocol(cfg: Config) -> Dict[str, Any]:
    train_dataset_cfg = deepcopy(cfg.get('train_dataloader', {}))
    val_dataset_cfg = deepcopy(cfg.get('val_dataloader', {}))
    test_dataset_cfg = deepcopy(cfg.get('test_dataloader', {}))
    train_steps = _pipeline_steps(train_dataset_cfg)
    step_types = [str(step.get('type')) for step in train_steps]
    keep_shape_step = next(
        (step for step in train_steps
         if step.get('type') == 'DualViewKeepShapeRotate'),
        None)
    convert_box_step = next(
        (step for step in train_steps
         if step.get('type') == 'ConvertBoxType'),
        None)
    classes = _extract_dataset_classes(train_dataset_cfg) or \
        _extract_dataset_classes(val_dataset_cfg) or \
        _extract_dataset_classes(test_dataset_cfg)
    sanity_warnings: List[str] = []
    keep_shape_enabled = keep_shape_step is not None
    dual_view_enabled = keep_shape_enabled or 'PackDualViewDetInputs' in step_types
    dual_view_pack_enabled = 'PackDualViewDetInputs' in step_types
    if keep_shape_enabled and not dual_view_pack_enabled:
        sanity_warnings.append(
            'DualViewKeepShapeRotate is enabled but PackDualViewDetInputs is missing.')
    if dual_view_pack_enabled and not keep_shape_enabled:
        sanity_warnings.append(
            'PackDualViewDetInputs is enabled without DualViewKeepShapeRotate.')

    box_representation = None
    if convert_box_step is not None:
        box_representation = convert_box_step.get('box_type_mapping')
    if box_representation is None:
        box_representation = _first_nested_value(
            cfg.get('model', {}), ('predict_box_type', 'box_type'))
    angle_mode = cfg.get('angle_version')
    if angle_mode is None:
        angle_mode = _first_nested_value(
            cfg.get('model', {}), ('angle_version', 'angle_mode'))

    dataset_name = _describe_dataset_split(train_dataset_cfg).get('dataset_type') or \
        _describe_dataset_split(val_dataset_cfg).get('dataset_type') or \
        _describe_dataset_split(test_dataset_cfg).get('dataset_type')
    return dict(
        dataset_name=dataset_name,
        class_count=len(classes) if classes is not None else None,
        dataset_classes=classes,
        angle_mode=angle_mode,
        box_representation=box_representation,
        keep_shape_rotate_enabled=keep_shape_enabled,
        keep_shape_rotate=deepcopy(keep_shape_step),
        dual_view_enabled=dual_view_enabled,
        dual_view_pack_enabled=dual_view_pack_enabled,
        dual_view_transform_enabled=keep_shape_enabled,
        dataset_sanity_warnings=sanity_warnings)


def _infer_model_flags(cfg: Config) -> Dict[str, Any]:
    model_cfg = deepcopy(cfg.get('model', {}))
    model_type = model_cfg.get('type')
    if model_type == 'ReDetSelfDistillRE':
        kd_cfg = model_cfg.get('kd_cfg', {})
        re_cfg = model_cfg.get('re_consistency_cfg', {})
        coupling_cfg = model_cfg.get('coupling_cfg', {})
        teacher_stability_cfg = model_cfg.get('teacher_stability_cfg', {})
        use_re = bool(model_cfg.get('use_re', True))
        use_coupling = bool(model_cfg.get('use_coupling', False))
        probe_enabled = bool(model_cfg.get('probe_enabled', True))
        re_target_branch = model_cfg.get('re_target_branch', 'probe')
        if not use_re:
            re_active = False
            re_inactive_reason = 'not_requested'
        elif re_target_branch == 'probe' and not probe_enabled:
            re_active = False
            re_inactive_reason = 'probe_disabled'
        else:
            re_active = True
            re_inactive_reason = None
        return dict(
            use_teacher_student_decouple=model_cfg.get(
                'use_teacher_student_decouple', True),
            use_kd=model_cfg.get('use_kd', True),
            use_re=use_re,
            use_coupling=use_coupling,
            teacher_stability_enabled=teacher_stability_cfg.get(
                'enabled', False),
            teacher_release_enabled=teacher_stability_cfg.get(
                'release_enabled', True),
            teacher_stability_bootstrap_mode=teacher_stability_cfg.get(
                'bootstrap_mode', 'frozen_teacher'),
            teacher_stability_min_anchor_iter=teacher_stability_cfg.get(
                'min_anchor_iter', 0),
            teacher_stability_downturn_margin=teacher_stability_cfg.get(
                'downturn_margin', 0.01),
            teacher_stability_downturn_patience=teacher_stability_cfg.get(
                'downturn_patience', 10),
            teacher_stability_release_base_momentum=teacher_stability_cfg.get(
                'release_base_momentum', 0.999),
            probe_enabled=probe_enabled,
            re_target_branch=re_target_branch,
            re_requested=use_re,
            re_active=re_active,
            re_inactive_reason=re_inactive_reason,
            use_probe=probe_enabled,
            ratio_gate_mode=model_cfg.get('ratio_gate_mode', 'gaussian'),
            probe_detach_backbone=model_cfg.get('probe_detach_backbone', True),
            strict_re_semantics=model_cfg.get('strict_re_semantics', False),
            re_zero_warn_patience=model_cfg.get('re_zero_warn_patience', 3),
            re_zero_warn_threshold=model_cfg.get('re_zero_warn_threshold', 1e-8),
            enable_grad_diagnostics=model_cfg.get(
                'enable_grad_diagnostics', False),
            enable_gate_diagnostics=model_cfg.get(
                'enable_gate_diagnostics', False),
            enable_teacher_student_diagnostics=model_cfg.get(
                'enable_teacher_student_diagnostics', False),
            diagnostics_interval=model_cfg.get('diagnostics_interval', 50),
            kd_start_epoch=kd_cfg.get('start_epoch', 1),
            kd_stop_epoch=kd_cfg.get('stop_epoch', kd_cfg.get('end_epoch')),
            re_start_epoch=re_cfg.get('start_epoch', 1),
            re_stop_epoch=re_cfg.get('stop_epoch', re_cfg.get('end_epoch')),
            coupling_start_epoch=coupling_cfg.get('start_epoch', 1),
            coupling_stop_epoch=coupling_cfg.get(
                'stop_epoch', coupling_cfg.get('end_epoch')))
    return dict(
        use_teacher_student_decouple=False,
        use_kd=False,
        use_re=False,
        use_coupling=False,
        teacher_stability_enabled=False,
        teacher_release_enabled=False,
        teacher_stability_bootstrap_mode='frozen_teacher',
        teacher_stability_min_anchor_iter=0,
        teacher_stability_downturn_margin=0.01,
        teacher_stability_downturn_patience=10,
        teacher_stability_release_base_momentum=0.999,
        probe_enabled=False,
        re_target_branch='probe',
        re_requested=False,
        re_active=False,
        re_inactive_reason='not_requested',
        use_probe=False,
        ratio_gate_mode='off',
        probe_detach_backbone=None,
        strict_re_semantics=False,
        re_zero_warn_patience=3,
        re_zero_warn_threshold=1e-8,
        enable_grad_diagnostics=False,
        enable_gate_diagnostics=False,
        enable_teacher_student_diagnostics=False,
        diagnostics_interval=50,
        kd_start_epoch=None,
        kd_stop_epoch=None,
        re_start_epoch=None,
        re_stop_epoch=None,
        coupling_start_epoch=None,
        coupling_stop_epoch=None)


def infer_experiment_metadata(cfg: Config,
                              work_dir: str | Path,
                              model: Optional[torch.nn.Module] = None) -> Dict[str, Any]:
    work_dir = Path(work_dir)
    dataset_splits = dict(
        train=_describe_dataset_split(cfg.get('train_dataloader', {})),
        val=_describe_dataset_split(cfg.get('val_dataloader', {})),
        test=_describe_dataset_split(cfg.get('test_dataloader', {})))
    val_equals_test = dataset_splits['val'].get('ann_file') == \
        dataset_splits['test'].get('ann_file')
    dataset_protocol = _infer_dataset_protocol(cfg)

    metadata = dict(cfg.get('experiment_meta', {}))
    metadata.update(
        experiment_name=metadata.get(
            'experiment_name',
            cfg.get('experiment_name',
                    Path(getattr(cfg, 'filename', work_dir.name)).stem)),
        method_name=metadata.get(
            'method_name',
            cfg.get('experiment_name',
                    Path(getattr(cfg, 'filename', work_dir.name)).stem)),
        config_path=str(Path(getattr(cfg, 'filename', '')).resolve())
        if getattr(cfg, 'filename', None) else None,
        output_dir=str(work_dir.resolve()),
        seed=cfg.get('randomness', {}).get('seed'),
        dataset_splits=dataset_splits,
        dataset_protocol=dataset_protocol,
        dataset_name=dataset_protocol.get('dataset_name'),
        class_count=dataset_protocol.get('class_count'),
        dataset_classes=dataset_protocol.get('dataset_classes'),
        angle_mode=dataset_protocol.get('angle_mode'),
        box_representation=dataset_protocol.get('box_representation'),
        keep_shape_rotate_enabled=dataset_protocol.get(
            'keep_shape_rotate_enabled'),
        dual_view_enabled=dataset_protocol.get('dual_view_enabled'),
        dual_view_pack_enabled=dataset_protocol.get('dual_view_pack_enabled'),
        dataset_sanity_warnings=dataset_protocol.get('dataset_sanity_warnings'),
        val_equals_test=val_equals_test,
        val_equals_test_protocol=val_equals_test)
    metadata.update(_infer_model_flags(cfg))
    dataset_warnings = list(metadata.get('dataset_sanity_warnings') or [])
    if metadata.get('use_re') and not metadata.get('dual_view_enabled'):
        dataset_warnings.append(
            'use_re=True but the training pipeline does not expose dual-view inputs.')
    metadata['dataset_sanity_warnings'] = dataset_warnings

    if model is not None and hasattr(model, 'get_ablation_metadata'):
        metadata.update(model.get_ablation_metadata())
    return metadata


def analyze_grad_topology(model: torch.nn.Module) -> Dict[str, Any]:
    def _param_stats(module: Optional[torch.nn.Module]) -> Dict[str, Any]:
        if module is None:
            return dict(total_params=0, trainable_params=0)
        total_params = sum(param.numel() for param in module.parameters())
        trainable_params = sum(param.numel() for param in module.parameters()
                               if param.requires_grad)
        return dict(
            total_params=total_params,
            trainable_params=trainable_params,
            requires_grad_all_false=trainable_params == 0)

    teacher = getattr(model, 'teacher', None)
    student = getattr(model, 'student', None)
    probe_neck = getattr(model, 'probe_neck', None)
    probe_head = getattr(model, 'probe_head', None)
    teacher_momentum = getattr(model, 'teacher_momentum', None)

    teacher_param_ids = {}
    if teacher is not None:
        teacher_param_ids = {
            id(param): name for name, param in teacher.named_parameters()
        }
    shared_params = []
    if student is not None and teacher_param_ids:
        for name, param in student.named_parameters():
            if id(param) in teacher_param_ids:
                shared_params.append(
                    dict(student=name, teacher=teacher_param_ids[id(param)]))

    bn_train_states = []
    if teacher is not None:
        for name, module in teacher.named_modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                bn_train_states.append(dict(name=name, training=module.training))

    trainable_roots = []
    for root_name in ('student', 'probe_neck', 'probe_head', 'teacher'):
        module = getattr(model, root_name, None)
        if module is None:
            continue
        trainable = sum(param.numel() for param in module.parameters()
                        if param.requires_grad)
        if trainable > 0:
            trainable_roots.append(dict(module=root_name,
                                        trainable_params=trainable))

    return dict(
        model_type=model.__class__.__name__,
        has_teacher=teacher is not None,
        teacher=_param_stats(teacher),
        teacher_momentum=_param_stats(teacher_momentum),
        student=_param_stats(student),
        probe_neck=_param_stats(probe_neck),
        probe_head=_param_stats(probe_head),
        probe_detach_backbone=getattr(model, 'probe_detach_backbone', None),
        kd_targets_detached=bool(getattr(model, 'use_kd', False)),
        re_targets_detached=bool(getattr(model, 'use_re', False)),
        teacher_stability_enabled=bool(
            getattr(model, 'teacher_stability_enabled', False)),
        teacher_release_enabled=bool(
            getattr(model, 'teacher_release_enabled', False)),
        teacher_bn_states=bn_train_states,
        trainable_roots=trainable_roots,
        shared_parameter_refs=shared_params,
        shared_parameter_count=len(shared_params))


def format_grad_topology_text(info: Dict[str, Any]) -> str:
    lines = [
        f"model_type: {info.get('model_type')}",
        f"has_teacher: {info.get('has_teacher')}",
        f"teacher.requires_grad_all_false: "
        f"{info.get('teacher', {}).get('requires_grad_all_false')}",
        f"teacher.trainable_params: {info.get('teacher', {}).get('trainable_params')}",
        f"teacher_momentum.trainable_params: "
        f"{info.get('teacher_momentum', {}).get('trainable_params')}",
        f"student.trainable_params: {info.get('student', {}).get('trainable_params')}",
        f"probe_neck.trainable_params: {info.get('probe_neck', {}).get('trainable_params')}",
        f"probe_head.trainable_params: {info.get('probe_head', {}).get('trainable_params')}",
        f"probe_detach_backbone: {info.get('probe_detach_backbone')}",
        f"kd_targets_detached: {info.get('kd_targets_detached')}",
        f"re_targets_detached: {info.get('re_targets_detached')}",
        f"teacher_stability_enabled: {info.get('teacher_stability_enabled')}",
        f"teacher_release_enabled: {info.get('teacher_release_enabled')}",
        f"shared_parameter_count: {info.get('shared_parameter_count')}",
    ]
    if info.get('trainable_roots'):
        lines.append('trainable_roots:')
        for item in info['trainable_roots']:
            lines.append(f"  - {item['module']}: {item['trainable_params']}")
    if info.get('teacher_bn_states'):
        bn_training = sum(
            1 for item in info['teacher_bn_states'] if item['training'])
        lines.append(f'teacher_bn_training_modules: {bn_training}')
    if info.get('shared_parameter_refs'):
        lines.append('shared_parameter_examples:')
        for item in info['shared_parameter_refs'][:10]:
            lines.append(f"  - teacher:{item['teacher']} <-> student:{item['student']}")
    return '\n'.join(lines) + '\n'


def _resolve_checkpoint_paths(work_dir: Path) -> Dict[str, Optional[str]]:
    best_candidates = sorted(work_dir.glob('best*.pth'))
    epoch_candidates = sorted(
        work_dir.glob('epoch_*.pth'),
        key=lambda path: int(path.stem.split('_')[-1]))
    last_checkpoint = work_dir / 'last_checkpoint'
    last_checkpoint_path = None
    if last_checkpoint.is_file():
        try:
            last_checkpoint_path = last_checkpoint.read_text(
                encoding='utf-8').strip()
        except Exception:
            last_checkpoint_path = None

    return dict(
        best_checkpoint=str(best_candidates[-1].resolve())
        if best_candidates else None,
        final_checkpoint=str(Path(last_checkpoint_path).resolve())
        if last_checkpoint_path else (
            str(epoch_candidates[-1].resolve()) if epoch_candidates else None))


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open('r', encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def _load_existing_epoch_rows(work_dir: Path) -> List[Dict[str, Any]]:
    metrics_json = load_json(work_dir / 'metrics_epoch.json')
    if isinstance(metrics_json, dict) and isinstance(metrics_json.get('epochs'), list):
        return [dict(row) for row in metrics_json['epochs']]
    return _read_csv_rows(work_dir / 'metrics_epoch.csv')


def _merge_epoch_rows(existing_rows: List[Dict[str, Any]],
                      new_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_epoch: Dict[int, Dict[str, Any]] = {}

    def _normalized_epoch(row: Dict[str, Any]) -> Optional[int]:
        value = row.get('epoch')
        if value is None:
            return None
        try:
            return int(float(value))
        except Exception:
            return None

    for source_rows in (existing_rows, new_rows):
        for row in source_rows:
            epoch = _normalized_epoch(row)
            if epoch is None:
                continue
            merged = {}
            if epoch in by_epoch:
                merged.update(by_epoch[epoch])
            merged.update(dict(row))
            merged['epoch'] = epoch
            by_epoch[epoch] = merged

    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def _parse_bool_text(value: Any) -> Optional[bool]:
    if value in (True, 'True', 'true', '1', 1):
        return True
    if value in (False, 'False', 'false', '0', 0):
        return False
    return None


def _parse_float_text(value: Any) -> Optional[float]:
    if value in (None, '', 'NA', 'None'):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _parse_int_text(value: Any) -> Optional[int]:
    parsed = _parse_float_text(value)
    if parsed is None:
        return None
    return int(parsed)


def _first_true_iter(rows: List[Dict[str, Any]], predicate) -> Optional[int]:
    for row in rows:
        if predicate(row):
            return _parse_int_text(row.get('global_iter')) or \
                _parse_int_text(row.get('iter')) or \
                _parse_int_text(row.get('epoch'))
    return None


def _first_true_row(rows: List[Dict[str, Any]], predicate) -> Optional[Dict[str, Any]]:
    for row in rows:
        if predicate(row):
            return row
    return None


def summarize_re_runtime(work_dir: str | Path,
                         metadata: Dict[str, Any]) -> Dict[str, Any]:
    work_dir = Path(work_dir)
    gradient_rows = _read_csv_rows(work_dir / 'gradient_diagnostics.csv')
    gate_rows = _read_csv_rows(work_dir / 'gate_diagnostics.csv')

    re_requested = _parse_bool_text(metadata.get('re_requested'))
    re_active = _parse_bool_text(metadata.get('re_active'))
    re_target_branch = str(metadata.get('re_target_branch') or '').strip().lower()
    re_inactive_reason = str(metadata.get('re_inactive_reason') or '').strip()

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
    first_branch_selected_iter = _first_true_iter(
        gradient_rows,
        lambda row: str(row.get('re_path_status') or '').startswith('computed_'))

    schedule_rows = gate_rows if gate_rows else gradient_rows

    def _schedule_active(row: Dict[str, Any]) -> bool:
        scheduled = _parse_bool_text(row.get('re_schedule_active'))
        if scheduled is not None:
            return scheduled
        for key in ('re_scale_value', 're_scale_unclamped_value', 're_scale'):
            value = _parse_float_text(row.get(key))
            if value is not None:
                return value > 0
        return False

    schedule_ever_active = None
    first_schedule_active_iter = None
    if schedule_rows:
        first_schedule_active_iter = _first_true_iter(schedule_rows,
                                                     _schedule_active)
        schedule_ever_active = first_schedule_active_iter is not None

    in_total_loss_ever = None
    first_in_total_loss_iter = None
    if gradient_rows:
        first_in_total_loss_iter = _first_true_iter(
            gradient_rows,
            lambda row: _parse_bool_text(row.get('re_in_total_loss')) is True)
        in_total_loss_ever = first_in_total_loss_iter is not None

    grad_nonzero_ever = None
    first_grad_nonzero_iter = None
    if gradient_rows:
        first_grad_nonzero_iter = _first_true_iter(
            gradient_rows,
            lambda row: (_parse_float_text(row.get('g_re_norm')) or 0.0) > 1e-12)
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
        re_runtime_diagnostics_source=str(work_dir.resolve())
        if gradient_rows or gate_rows else None)


def summarize_teacher_stability_runtime(
        work_dir: str | Path, metadata: Dict[str, Any]) -> Dict[str, Any]:
    work_dir = Path(work_dir)
    stability_rows = _read_csv_rows(work_dir / 'teacher_stability_diagnostics.csv')

    enabled = _parse_bool_text(metadata.get('teacher_stability_enabled'))
    release_enabled = _parse_bool_text(metadata.get('teacher_release_enabled'))

    if enabled is not True:
        return dict(
            teacher_stability_runtime_state='not_requested',
            teacher_stability_anchor_ever_active=False,
            teacher_stability_release_ever_active=False,
            teacher_stability_momentum_used_ever=False,
            teacher_stability_first_anchor_iter=None,
            teacher_stability_first_release_iter=None,
            teacher_stability_first_momentum_re_iter=None,
            teacher_stability_release_gate_max=None,
            teacher_stability_release_gate_mean=None,
            teacher_stability_anchor_source=None,
            teacher_stability_anchor_reason=None,
            teacher_stability_runtime_rows=0,
            teacher_stability_runtime_source=None)

    if not stability_rows:
        return dict(
            teacher_stability_runtime_state='enabled_no_diagnostics',
            teacher_stability_anchor_ever_active=None,
            teacher_stability_release_ever_active=None,
            teacher_stability_momentum_used_ever=None,
            teacher_stability_first_momentum_iter=None,
            teacher_stability_first_anchor_iter=None,
            teacher_stability_first_anchor_epoch=None,
            teacher_stability_first_release_iter=None,
            teacher_stability_first_momentum_re_iter=None,
            teacher_stability_release_gate_max=None,
            teacher_stability_release_gate_mean=None,
            teacher_stability_anchor_source=metadata.get('teacher_anchor_source'),
            teacher_stability_anchor_reason=metadata.get('teacher_anchor_reason'),
            teacher_stability_runtime_rows=0,
            teacher_stability_runtime_source=None)

    def _anchor_effective(row: Dict[str, Any]) -> bool:
        pending_applied = _parse_bool_text(
            row.get('teacher_anchor_pending_applied'))
        if pending_applied is True:
            return True
        active = _parse_bool_text(row.get('teacher_anchor_active')) is True
        anchor_iter = _parse_int_text(row.get('teacher_anchor_iter')) or 0
        return active and anchor_iter > 0

    anchor_ever_active = any(_anchor_effective(row) for row in stability_rows)
    first_anchor_row = _first_true_row(stability_rows, _anchor_effective)
    first_anchor_iter = None
    first_anchor_epoch = None
    if first_anchor_row is not None:
        first_anchor_iter = _parse_int_text(first_anchor_row.get('global_iter')) or \
            _parse_int_text(first_anchor_row.get('iter')) or \
            _parse_int_text(first_anchor_row.get('teacher_anchor_iter')) or \
            _parse_int_text(first_anchor_row.get('epoch'))
        first_anchor_epoch = _parse_int_text(
            first_anchor_row.get('teacher_anchor_epoch')) or \
            _parse_int_text(first_anchor_row.get('epoch'))
    first_release_iter = _first_true_iter(
        stability_rows,
        lambda row: (_parse_float_text(row.get('teacher_release_gate')) or 0.0)
        > 1e-12)
    first_momentum_iter = _first_true_iter(
        stability_rows,
        lambda row: (_parse_float_text(
            row.get('teacher_kd_momentum_weight')) or 0.0) > 1e-12 or
        str(row.get('teacher_re_teacher_role') or '').strip().lower()
        == 'momentum')
    first_momentum_re_iter = _first_true_iter(
        stability_rows,
        lambda row: str(row.get('teacher_re_teacher_role') or '').strip().lower()
        == 'momentum')

    release_values = [
        float(value) for value in (
            _parse_float_text(row.get('teacher_release_gate'))
            for row in stability_rows)
        if value is not None
    ]
    release_gate_max = max(release_values) if release_values else None
    release_gate_mean = (sum(release_values) / len(release_values)
                         if release_values else None)
    release_ever_active = first_release_iter is not None
    momentum_used_ever = first_momentum_iter is not None

    anchor_rows = [row for row in stability_rows if _anchor_effective(row)]
    anchor_source = None
    anchor_reason = None
    if anchor_rows:
        anchor_source = anchor_rows[0].get('teacher_anchor_source')
        anchor_reason = anchor_rows[0].get('teacher_anchor_reason')

    if anchor_ever_active is not True:
        runtime_state = 'bootstrap_only'
    elif release_enabled is not True or release_ever_active is not True:
        runtime_state = 'anchor_only'
    elif momentum_used_ever is not True:
        runtime_state = 'anchor_release_no_momentum_route'
    else:
        runtime_state = 'anchor_release_active'

    return dict(
        teacher_stability_runtime_state=runtime_state,
        teacher_stability_anchor_ever_active=anchor_ever_active,
        teacher_stability_release_ever_active=release_ever_active,
        teacher_stability_momentum_used_ever=momentum_used_ever,
        teacher_stability_first_momentum_iter=first_momentum_iter,
        teacher_stability_first_anchor_iter=first_anchor_iter,
        teacher_stability_first_anchor_epoch=first_anchor_epoch,
        teacher_stability_first_release_iter=first_release_iter,
        teacher_stability_first_momentum_re_iter=first_momentum_re_iter,
        teacher_stability_release_gate_max=release_gate_max,
        teacher_stability_release_gate_mean=release_gate_mean,
        teacher_stability_anchor_source=anchor_source,
        teacher_stability_anchor_reason=anchor_reason,
        teacher_stability_runtime_rows=len(stability_rows),
        teacher_stability_runtime_source=str(work_dir.resolve()))


def build_final_summary(metadata: Dict[str, Any],
                        epoch_rows: List[Dict[str, Any]],
                        work_dir: str | Path,
                        speed_payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    work_dir = Path(work_dir)
    map_rows = [row for row in epoch_rows if row.get('val_mAP') is not None]
    best_row = max(map_rows, key=lambda row: row['val_mAP']) if map_rows else None
    final_row = max(map_rows, key=lambda row: row['epoch']) if map_rows else \
        (epoch_rows[-1] if epoch_rows else None)

    checkpoints = _resolve_checkpoint_paths(work_dir)
    summary = dict(metadata)
    summary.update(
        best_epoch=best_row.get('epoch') if best_row else None,
        best_mAP=best_row.get('val_mAP') if best_row else None,
        final_epoch=final_row.get('epoch') if final_row else None,
        final_epoch_mAP=final_row.get('val_mAP') if final_row else None,
        best_checkpoint=checkpoints['best_checkpoint'],
        final_checkpoint=checkpoints['final_checkpoint'],
        metrics_epoch_path=str((work_dir / 'metrics_epoch.json').resolve())
        if epoch_rows else None)
    re_runtime_summary = summarize_re_runtime(work_dir, metadata)
    summary['re_runtime_summary'] = re_runtime_summary
    summary.update(re_runtime_summary)
    teacher_stability_runtime = summarize_teacher_stability_runtime(
        work_dir, metadata)
    summary['teacher_stability_runtime'] = teacher_stability_runtime
    summary.update(teacher_stability_runtime)
    effective_anchor_iter = teacher_stability_runtime.get(
        'teacher_stability_first_anchor_iter')
    effective_anchor_epoch = teacher_stability_runtime.get(
        'teacher_stability_first_anchor_epoch')
    effective_anchor_source = teacher_stability_runtime.get(
        'teacher_stability_anchor_source')
    effective_anchor_reason = teacher_stability_runtime.get(
        'teacher_stability_anchor_reason')
    if effective_anchor_iter is not None:
        raw_anchor_iter = summary.get('teacher_anchor_iter')
        if raw_anchor_iter != effective_anchor_iter:
            summary['teacher_anchor_iter_raw'] = raw_anchor_iter
        summary['teacher_anchor_iter'] = effective_anchor_iter
    if effective_anchor_epoch is not None:
        raw_anchor_epoch = summary.get('teacher_anchor_epoch')
        if raw_anchor_epoch != effective_anchor_epoch:
            summary['teacher_anchor_epoch_raw'] = raw_anchor_epoch
        summary['teacher_anchor_epoch'] = effective_anchor_epoch
    if effective_anchor_source is not None:
        raw_anchor_source = summary.get('teacher_anchor_source')
        if raw_anchor_source != effective_anchor_source:
            summary['teacher_anchor_source_raw'] = raw_anchor_source
        summary['teacher_anchor_source'] = effective_anchor_source
    if effective_anchor_reason is not None:
        raw_anchor_reason = summary.get('teacher_anchor_reason')
        if raw_anchor_reason != effective_anchor_reason:
            summary['teacher_anchor_reason_raw'] = raw_anchor_reason
        summary['teacher_anchor_reason'] = effective_anchor_reason

    if speed_payload:
        summary['speed'] = speed_payload
        summary['fps'] = speed_payload.get('fps')
        summary['latency_ms'] = speed_payload.get('avg_latency_ms')
        summary['benchmark_mode'] = speed_payload.get(
            'benchmark_mode', speed_payload.get('primary_benchmark_mode'))
        if speed_payload.get('end_to_end'):
            summary['end_to_end_fps'] = speed_payload['end_to_end'].get('fps')
            summary['end_to_end_latency_ms'] = \
                speed_payload['end_to_end'].get('avg_latency_ms')
        if speed_payload.get('model_only'):
            summary['model_only_fps'] = speed_payload['model_only'].get('fps')
            summary['model_only_latency_ms'] = \
                speed_payload['model_only'].get('avg_latency_ms')

    return summary


def export_experiment_artifacts(work_dir: str | Path,
                                cfg: Optional[Config] = None,
                                model: Optional[torch.nn.Module] = None,
                                speed_payload: Optional[Dict[str, Any]] = None
                                ) -> Dict[str, Any]:
    work_dir = Path(work_dir)
    if cfg is None:
        config_path = find_config_file(work_dir)
        if config_path is not None:
            cfg = Config.fromfile(str(config_path))

    metadata = {}
    if cfg is not None:
        metadata = infer_experiment_metadata(cfg, work_dir, model=model)
        write_json(work_dir / 'experiment_meta.json', metadata)

    topology = None
    if model is not None:
        topology = analyze_grad_topology(model)
        write_json(work_dir / 'grad_topology.json', topology)
        (work_dir / 'grad_topology.txt').write_text(
            format_grad_topology_text(topology), encoding='utf-8')

    epoch_rows: List[Dict[str, Any]] = []
    existing_epoch_rows = _load_existing_epoch_rows(work_dir)
    scalars_paths = find_all_scalars_files(work_dir)
    if scalars_paths:
        records: List[Dict[str, Any]] = []
        for scalars_path in scalars_paths:
            records.extend(load_scalar_records(scalars_path))
        epoch_rows = aggregate_epoch_metrics(
            records,
            val_equals_test=bool(metadata.get('val_equals_test_protocol')))
        epoch_rows = _merge_epoch_rows(existing_epoch_rows, epoch_rows)
        write_json(work_dir / 'metrics_epoch.json',
                   dict(scalars_path=str(scalars_paths[-1].resolve()),
                        scalars_paths=[str(path.resolve()) for path in scalars_paths],
                        epochs=epoch_rows))
        write_csv(work_dir / 'metrics_epoch.csv', epoch_rows)
    elif existing_epoch_rows:
        epoch_rows = existing_epoch_rows

    summary = build_final_summary(metadata, epoch_rows, work_dir, speed_payload)
    write_json(work_dir / 'final_summary.json', summary)

    return dict(metadata=metadata, topology=topology, epoch_rows=epoch_rows,
                summary=summary)
