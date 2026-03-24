# Paper-Style Analysis Pipeline

These scripts add a report-ready analysis layer on top of the existing `output_*`
experiment packages. They do not change training semantics.

## Scripts

- `build_plot_dataset.py`
  - Scans legacy and new experiment directories.
  - Normalizes metadata, metrics, speed, vis paths, and epoch curves.
  - Writes `plot_ready_summary.csv`, `plot_ready_summary.json`, `epoch_cache/`,
    and `plotting_warnings.txt`.

- `render_ablation_table.py`
  - Reads `plot_ready_summary`.
  - Exports `table01_redet_main_ablation.csv` and `.md`.

- `plot_paper_style.py`
  - Reads `plot_ready_summary`.
  - Exports:
    - `fig01_redet_main_ablation`
    - `fig02_map_vs_epoch_main_compare`
    - `fig03_loss_decomposition_*`
    - `fig04_schedule_ablation`
    - `fig05_ratio_gate_ablation`
    - `fig06_speed_accuracy_tradeoff`
    - `fig08_seed_variance` when multi-seed data exists
  - Also writes `label_map.json`, `plot_manifest.json`, and appends warnings.

- `render_qualitative_grid.py`
  - Reads `plot_ready_summary`.
  - Builds:
    - `fig07_qualitative_comparison_<case>.png/.pdf`
    - `fig07_qualitative_grid.png/.pdf`
  - Reuses existing `analysis_best/vis` images and draws GT from HRSC XML.

## Typical Usage

```bash
python scripts/analysis/build_plot_dataset.py \
  --roots output_1 output_2 output_3 output_4 output_5 \
  --out-dir output_5/paper_report

python scripts/analysis/render_ablation_table.py \
  --summary output_5/paper_report/plot_ready_summary.csv \
  --out-dir output_5/paper_report/tables

python scripts/analysis/plot_paper_style.py \
  --summary output_5/paper_report/plot_ready_summary.csv \
  --out-dir output_5/paper_report/figures

python scripts/analysis/render_qualitative_grid.py \
  --summary output_5/paper_report/plot_ready_summary.csv \
  --out-dir output_5/paper_report/figures \
  --num-cases 4
```

## Compatibility Notes

- Old `tools/analysis_tools/*.py` scripts are unchanged.
- Missing fields fall back to:
  1. `final_summary.json` / `experiment_meta.json` / `metrics_epoch.csv`
  2. `metrics_epoch.json` / `metrics_best.json` / `metrics_epoch100.json`
  3. `summary.md`, config text, naming rules, and legacy `scalars.json`
- All fallback failures are logged into `plotting_warnings.txt` instead of
  aborting the whole run.
