# ReDet Ablation Workflow

This repository is an experiment workspace built on top of MMRotate. The
scripts below keep the existing `tools/train.py` and `work_dirs/` habits, while
adding reproducible ReDet ablations, structured exports and plotting utilities.

## Main 5x2 Matrix

Core configs live under `configs/redet/`:

- `redet_plain_probe0.py`
- `redet_plain_probe1.py`
- `redet_decoupled_probe0.py`
- `redet_decoupled_probe1.py`
- `redet_decoupled_kd_probe0.py`
- `redet_decoupled_kd_probe1.py`
- `redet_decoupled_re_probe0.py`
- `redet_decoupled_re_probe1.py`
- `redet_decoupled_kdre_probe0.py`
- `redet_decoupled_kdre_probe1.py`

`decoupled` is the canonical public naming. Legacy `decouple_*` configs remain
as compatibility aliases and should not be used in new experiment names.

Run the whole matrix:

```bash
python tools/analysis_tools/launch_redet_ablation.py --group main
```

Run only the `probe=1` half:

```bash
python tools/analysis_tools/launch_redet_ablation.py --group probe1
```

Dry-run the commands first:

```bash
python tools/analysis_tools/launch_redet_ablation.py --group main --dry-run
```

## Training Strategy Ablation

Example fixed configs:

- `redet_decoupled_kdre_probe1_stop25.py`
- `redet_decoupled_kdre_probe1_gateoff.py`
- `redet_decoupled_kdre_probe1_gatesimple.py`

Run the predefined stop25 strategy group:

```bash
python tools/analysis_tools/launch_redet_ablation.py --group strategy
```

Run one config with CLI overrides instead of creating a new file:

```bash
python tools/analysis_tools/launch_redet_ablation.py \
  --experiments redet_decoupled_kdre_probe1 \
  --shared-stop 25 \
  --gate-mode simple
```

Independent KD/RE scheduling:

```bash
python tools/analysis_tools/launch_redet_ablation.py \
  --experiments redet_decoupled_kdre_probe1 \
  --kd-start 5 \
  --kd-stop 25 \
  --re-start 10 \
  --re-stop 25
```

## Structured Export

Each new ablation config includes `ExperimentArtifactHook`, which writes:

- `experiment_meta.json`
- `grad_topology.json`
- `grad_topology.txt`
- `metrics_epoch.json`
- `metrics_epoch.csv`
- `final_summary.json`

Optional diagnostics can be enabled on ReDet wrapper configs with:

- `model.enable_grad_diagnostics=True`
- `model.enable_gate_diagnostics=True`
- `model.enable_teacher_student_diagnostics=True`
- `model.diagnostics_interval=50`

When enabled, `DiagnosticsArtifactHook` writes:

- `diagnostics_meta.json`
- `gradient_diagnostics.csv`
- `gate_diagnostics.csv`
- `teacher_student_diagnostics.csv`

Example:

```bash
python tools/train.py configs/redet/redet_decoupled_kdre_probe0.py \
  --cfg-options \
    model.enable_grad_diagnostics=True \
    model.enable_gate_diagnostics=True \
    model.enable_teacher_student_diagnostics=True \
    model.diagnostics_interval=50
```

Plot those diagnostics afterwards:

```bash
python tools/analysis_tools/plot_redet_diagnostics.py \
  --work-dir work_dirs/redet_decoupled_kdre_probe0
```

You can also re-export an existing work dir manually:

```bash
python tools/analysis_tools/export_redet_experiment.py \
  --work-dir work_dirs/redet_decoupled_kdre_probe1
```

With optional speed benchmark:

```bash
python tools/analysis_tools/export_redet_experiment.py \
  --work-dir work_dirs/redet_decoupled_kdre_probe1 \
  --benchmark
```

## Summary and Plots

Aggregate new `work_dirs/*` results together with older `output_*` folders:

```bash
python tools/analysis_tools/summarize_redet_ablations.py \
  --roots work_dirs output_2 output_3 output_4 output_5 output_6 \
  --out-dir output_redet_summary
```

Generate report figures:

```bash
python tools/analysis_tools/plot_redet_ablations.py \
  --summary-csv output_redet_summary/ablation_summary.csv \
  --out-dir output_redet_summary/figures \
  --formats png pdf
```

`plot_redet_ablations.py` requires `matplotlib` in the active Python
environment.

## Compatibility Notes

- Existing `tools/train.py` and `tools/test.py` behavior remains unchanged.
- Existing `output_1` to `output_4` directories are untouched.
- The new ReDet ablation flow is additive: new configs, new hook, new scripts.
- The current HRSC protocol still uses `val=test` unless you create a separate
  config for a different split. Nothing in this workflow silently changes that.

## Low-Priority TODO

- The benchmark script can later add a model-only timing mode that excludes
  `dataset[index]` and test-pipeline time. This is intentionally not implemented
  in the current change.
