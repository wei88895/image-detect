# HRSC2016 Paper Package README

This folder now contains both:

- a complete HRSC2016-only paper-writing package built from the current
  artifacts, and
- a transfer-ready multi-dataset manuscript draft in which the other two
  datasets are intentionally left blank until their experiments are completed.

## Recommended Reading Order

1. Multi-dataset manuscript draft with Dataset II / III sections intentionally
   left blank:
   [ieee_manuscript_partial_multidataset_draft.md](C:/Users/26021/Desktop/mmrotate/output_6/ieee_manuscript_partial_multidataset_draft.md)
2. Full HRSC2016 paper draft:
   [hrsc2016_paper_full_draft.md](C:/Users/26021/Desktop/mmrotate/output_6/hrsc2016_paper_full_draft.md)
3. Captions and main table text:
   [hrsc2016_paper_captions_and_tables.md](C:/Users/26021/Desktop/mmrotate/output_6/hrsc2016_paper_captions_and_tables.md)
4. Claim-evidence audit:
   [hrsc2016_claim_evidence_audit.md](C:/Users/26021/Desktop/mmrotate/output_6/hrsc2016_claim_evidence_audit.md)
5. Figure-to-text alignment for the two main paper figures:
   [figure_to_text_alignment_fig01_fig02.md](C:/Users/26021/Desktop/mmrotate/output_6/figure_to_text_alignment_fig01_fig02.md)
6. Runtime-aware fill notes:
   [paper_fill_hrsc_ieee_runtime_aware.md](C:/Users/26021/Desktop/mmrotate/output_6/paper_fill_hrsc_ieee_runtime_aware.md)
7. RE-active wording note:
   [re_active_paper_text.md](C:/Users/26021/Desktop/mmrotate/output_6/re_active_paper_text.md)

## Core Supporting Artifacts

- Main runtime-aware table:
  [table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md)
- Main paper-style table:
  [table01_redet_main_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table01_redet_main_ablation.md)
- Plot-ready summary:
  [plot_ready_summary.csv](C:/Users/26021/Desktop/mmrotate/output_6/plot_ready_summary.csv)
- Main figures:
  [fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)
  [fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png)
  [fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png)
  [fig04_schedule_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig04_schedule_ablation.png)
  [fig05_ratio_gate_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig05_ratio_gate_ablation.png)
  [fig06_speed_accuracy_tradeoff.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig06_speed_accuracy_tradeoff.png)
  [fig07_qualitative_grid.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig07_qualitative_grid.png)
  [fig_re_active_vs_inactive_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig_re_active_vs_inactive_compare.png)

## What Is Already Done

- A multi-dataset manuscript draft is written in which the other two datasets
  are explicitly left blank rather than weakly guessed.
- The full HRSC2016 paper text is drafted in a form that can be transferred to
  an IEEE template.
- Table text and figure captions are separated for easier transfer.
- Main claims are audited against current evidence.
- The main figures are explicitly aligned to runtime-aware semantics.
- Overclaiming around RE, gate, schedule, and speed has been actively removed.

## What Is Intentionally Not Claimed Yet

- That RE has been stably proven to improve HRSC2016 in general.
- That old probe-off RE ablations already settled the RE question.
- That gate or stop25 has already been proven universally optimal.
- That the current speed figure is a pure model-only benchmark.

## What Is Left for Later

- Add the other datasets and then reopen cross-dataset generalization claims.
- If editable paper source files become available, transfer the current draft
  into the final template.
- If stronger gate or probe-on `KD+RE` diagnostics are needed, add them as new
  experiments rather than weakening the current paper's semantic honesty.

## Current End State

For the current writing phase, there is no obvious additional text-only step
left to execute inside the repository without either:

- an editable paper source file, or
- new experiments from other datasets, or
- additional diagnostics to strengthen currently conditional claims.
