# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional

from mmengine.hooks import Hook

from mmrotate.registry import HOOKS


def _unwrap_model(model):
    return model.module if hasattr(model, 'module') else model


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def _append_csv(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    file_exists = path.is_file()
    existing_rows = []
    if file_exists:
        with path.open('r', encoding='utf-8', newline='') as file:
            reader = csv.DictReader(file)
            existing_header = reader.fieldnames or []
            existing_rows = list(reader)
        if existing_header:
            for key in existing_header:
                if key not in fieldnames:
                    fieldnames.insert(0, key)
    needs_rewrite = file_exists and set(fieldnames) != set(existing_header)
    mode = 'w' if needs_rewrite else 'a'
    with path.open(mode, encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not file_exists or needs_rewrite:
            writer.writeheader()
        if needs_rewrite:
            for existing_row in existing_rows:
                writer.writerow({key: existing_row.get(key) for key in fieldnames})
        writer.writerow({key: row.get(key) for key in fieldnames})


@HOOKS.register_module()
class DiagnosticsArtifactHook(Hook):
    """Persist optional ReDet diagnostics without changing default training.

    The hook only writes artifacts when the model explicitly enables one of the
    diagnostics flags. Existing configs remain behavior-compatible.
    """

    priority = 'LOW'

    def __init__(self) -> None:
        self._meta_written = False

    def _diagnostics_meta(self, runner) -> Optional[Dict[str, Any]]:
        model = _unwrap_model(runner.model)
        if not hasattr(model, 'get_diagnostics_metadata'):
            return None
        payload = model.get_diagnostics_metadata()
        if not payload or not payload.get('enabled', False):
            return None
        payload.update(
            work_dir=str(Path(runner.work_dir).resolve()),
            benchmark_modes_available=['end_to_end', 'model_only', 'both'])
        return payload

    def _write_meta_if_needed(self, runner) -> None:
        if self._meta_written:
            return
        payload = self._diagnostics_meta(runner)
        if payload is None:
            return
        _write_json(Path(runner.work_dir) / 'diagnostics_meta.json', payload)
        self._meta_written = True

    def before_train(self, runner) -> None:
        self._write_meta_if_needed(runner)

    def after_train_iter(self,
                         runner,
                         batch_idx: int,
                         data_batch=None,
                         outputs=None) -> None:
        self._write_meta_if_needed(runner)
        model = _unwrap_model(runner.model)
        if not hasattr(model, 'pop_diagnostics_rows'):
            return
        rows = model.pop_diagnostics_rows()
        if not rows:
            return

        base = dict(
            epoch=int(runner.epoch) + 1,
            iter=int(batch_idx) + 1,
            global_iter=int(runner.iter) + 1)
        path_map = {
            'gradient': 'gradient_diagnostics.csv',
            'gate': 'gate_diagnostics.csv',
            'teacher_student': 'teacher_student_diagnostics.csv',
            'teacher_stability': 'teacher_stability_diagnostics.csv',
        }
        for name, payload in rows.items():
            filename = path_map.get(name)
            if filename is None:
                continue
            row = dict(base)
            row.update(payload)
            _append_csv(Path(runner.work_dir) / filename, row)
