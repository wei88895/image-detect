# RE Path Audit

## Scope

Target configs:

- `redet_decoupled_re_probe0`
- `redet_decoupled_kdre_probe0`

Target code paths:

- `mmrotate/models/detectors/redet_self_distill_re.py`
- `mmrotate/models/losses/self_distill_losses.py`
- `mmrotate/datasets/transforms/dual_view.py`

Target short-run diagnostics:

- `work_dirs/redet_decoupled_re_probe0_re_audit`
- `work_dirs/redet_decoupled_kdre_probe0_re_audit`

## Static Code Audit

### 1. Where RE inputs come from

- `DualViewKeepShapeRotate` generates `img_phi`, `gt_bboxes_phi`, `rot_angle`, and rotated metadata for the auxiliary view. See `mmrotate/datasets/transforms/dual_view.py:20`.
- `PackDualViewDetInputs` packs `img_phi` into each `DetDataSample` and stores rotated annotations / metainfo. See `mmrotate/datasets/transforms/dual_view.py:99`.

So the data path for RE is present even when `probe_enabled=False`.

### 2. Where RE loss is actually computed

- `_compute_re_losses()` is defined in `mmrotate/models/detectors/redet_self_distill_re.py:796`.
- Inside `_compute_re_losses()`, pseudo labels are generated from teacher predictions under `torch.no_grad()`.
- The rotated view is then forwarded through:
  - `self._extract_detector_feats(self.student, batch_inputs_phi)`
  - `self._extract_probe_feats(student_backbone_phi, student_neck_phi)`
  - `self.probe_head(probe_feats_phi)`
- The final RE terms are:
  - `eq_cls = sum(losses_phi['loss_cls'])`
  - `eq_bbox = sum(losses_phi['loss_bbox'])`

This means the current RE implementation is not a detector-head consistency loss. It is a **probe-head consistency loss**.

### 3. Where RE is added to total loss

- In `loss()`, the call site is gated by:
  - `if self.probe_enabled and self.use_re`
  - see `mmrotate/models/detectors/redet_self_distill_re.py:857`
- If that condition is false, the code does **not** call `_compute_re_losses()`. It instead assigns:
  - `re_losses = dict(eq_cls=zero, eq_bbox=zero)`
- Later, `loss_re_cls` and `loss_re_bbox` are always inserted into the loss dict:
  - `losses['loss_re_cls'] = ... * re_losses['eq_cls']`
  - `losses['loss_re_bbox'] = ... * re_losses['eq_bbox']`
  - see `mmrotate/models/detectors/redet_self_distill_re.py:981` and `mmrotate/models/detectors/redet_self_distill_re.py:983`

So under `probe_enabled=False`, RE still appears in the loss dict by name, but only as **zero placeholders**.

### 4. Which parameters would receive RE gradient if RE were active

- `_compute_re_losses()` uses `probe_head` outputs.
- `_extract_probe_feats()` detaches the source feature when `probe_detach_backbone=True`; see `mmrotate/models/detectors/redet_self_distill_re.py:642` and `mmrotate/models/detectors/redet_self_distill_re.py:650`.

Therefore, with the current design:

- if `probe_enabled=False`: no RE optimization path exists
- if `probe_enabled=True` and `probe_detach_backbone=True`: RE gradients should flow to `probe_neck` / `probe_head`, but not back into student backbone / neck
- if `probe_enabled=True` and `probe_detach_backbone=False`: RE gradients can flow back through the probe source into student detector features

### 5. Start/stop and gate logic

- `re_scale` is controlled only by `_epoch_scale(self.re_consistency_cfg)`; see `mmrotate/models/detectors/redet_self_distill_re.py:242` and `mmrotate/models/detectors/redet_self_distill_re.py:963`.
- `ratio_active` is computed from `kd_scale > 0 or re_scale > 0`; see `mmrotate/models/detectors/redet_self_distill_re.py:966`.

This is important: `re_scale` can be positive even when RE loss was skipped because `probe_enabled=False`. In that case:

- gate bookkeeping still runs
- `re_scale` looks active in logs
- but `re_losses['eq_cls']` / `re_losses['eq_bbox']` remain zero

So the current implementation can report an "active" RE schedule while having **no effective RE optimization**.

## Runtime Audit

Both short runs used:

- `model.enable_grad_diagnostics=True`
- `model.enable_gate_diagnostics=True`
- `model.enable_teacher_student_diagnostics=True`
- `model.diagnostics_interval=50`
- `model.re_consistency_cfg.start_epoch=0`
- `train_cfg.max_epochs=1`

The `kdre` short run also used:

- `model.kd_cfg.start_epoch=0`

### 1. `redet_decoupled_re_probe0_re_audit`

From `work_dirs/redet_decoupled_re_probe0_re_audit/gradient_diagnostics.csv`:

- `re_path_status = skipped_probe_disabled` for all recorded rows
- `re_probe_enabled = False`
- `re_has_aux_view = True`
- `re_eq_cls_value = 0.0`
- `re_eq_bbox_value = 0.0`
- `re_loss_value = 0.0`
- `re_in_total_loss = False`
- `re_requires_grad = False`
- `g_re_norm = empty`
- `re_grad_module_count = 0`
- `re_grad_modules = empty`

So RE was requested, the rotated view existed, but RE was skipped before `_compute_re_losses()` because `probe_enabled=False`.

### 2. `redet_decoupled_kdre_probe0_re_audit`

From `work_dirs/redet_decoupled_kdre_probe0_re_audit/gradient_diagnostics.csv`:

- `re_path_status = skipped_probe_disabled` for all recorded rows
- `re_probe_enabled = False`
- `re_has_aux_view = True`
- `re_eq_cls_value = 0.0`
- `re_eq_bbox_value = 0.0`
- `re_loss_value = 0.0`
- `re_in_total_loss = False`
- `re_requires_grad = False`
- `g_re_norm = empty`
- `re_grad_module_count = 0`
- `re_grad_modules = empty`

At the same time:

- `g_sup_norm` is non-zero
- `g_kd_norm` is non-zero
- `gate_diagnostics.csv` shows non-empty gate values

So the `kd+re` probe-off run is operational for supervision, KD, and gate bookkeeping, but not for RE optimization.

## Classification of the Failure Mode

For `probe off`, the current RE behavior matches:

- **(2) RE enters the loss bookkeeping only as zero / skipped terms**

It is **not** primarily:

- (1) "never enters any loss key at all" because `loss_re_cls` / `loss_re_bbox` are still created
- (3) "entered loss but no gradient returned to student" because the skip happens before any RE graph is built
- (4) "gradient went to wrong branch or was detached" in the probe-off case

The direct cause is the explicit gate:

- `if self.probe_enabled and self.use_re ... else zero`

## Bottom Line

### Does RE truly participate in optimization under `probe off`?

No.

### Why is `g_re_norm` empty?

Because `_compute_re_losses()` is never called when `probe_enabled=False`, so `loss_re_cls` and `loss_re_bbox` are built from zero tensors and have no gradient graph.

### What kind of issue is this?

It is a **design / implementation coupling issue**, exposed by a configuration combination that looks valid in metadata (`use_re=True`, `probe=False`) but is not functionally valid for the current code path.

### Smallest safe repair

To preserve old result reproducibility:

1. keep the current default behavior unchanged
2. add an explicit switch such as `re_target_branch='probe'` by default
3. when `use_re=True` and `probe_enabled=False` under `re_target_branch='probe'`, emit a warning or mark the experiment as `RE inactive`

If you want probe-off RE to become effective, the smallest functional extension is:

- add a new switch such as `re_target_branch='student'` or `allow_re_without_probe=True`
- implement an alternate RE loss path that does not depend on `probe_head`

A less clean but smaller fallback is:

- keep `probe_enabled=False` for supervision/inference
- build a hidden auxiliary probe path only for RE

That would preserve most existing logic, but it changes the semantic meaning of "probe off".
