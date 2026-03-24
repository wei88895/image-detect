# HRSC2016 Claim-Evidence Audit

This file audits the current HRSC2016-only paper package against the available
artifacts. Each claim is assigned one of three labels:

- `strong`: supported directly by current results and consistent with runtime
  semantics
- `conditional`: supported with explicit caveats
- `unsafe`: should not be written as a paper claim in the current version

## Strong Claims

### 1. Frozen decoupling is the strongest and most stable empirical result on HRSC2016

Evidence:

- [table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md)
- [fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)
- [fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png)

Why this is strong:

- `redet_decoupled_probe0` has the best main-line score: `0.9044`
- its epoch-wise trajectory is also visually stable
- the claim does not depend on disputed RE semantics

Recommended wording:

Frozen teacher-student decoupling provides the strongest and most stable
empirical gain in the current HRSC2016 ReDet line.

### 2. Legacy probe-off RE runs were inactive rather than effective

Evidence:

- [table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md)
- [fig_re_active_vs_inactive_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig_re_active_vs_inactive_compare.png)
- [re_active_paper_text.md](C:/Users/26021/Desktop/mmrotate/output_6/re_active_paper_text.md)

Why this is strong:

- `redet_decoupled_re_probe0` is explicitly `inactive_probe_disabled`
- `redet_decoupled_kdre_probe0` is explicitly `inactive_probe_disabled`
- this is a direct runtime-semantic correction, not an inference from curves

Recommended wording:

Earlier probe-off RE runs should not be interpreted as fair active RE evidence,
because runtime auditing shows that the RE path remained inactive under the
probe-disabled configuration.

### 3. Repaired student-branch and probe-branch RE runs can be genuinely active

Evidence:

- [table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md)
- [figure_to_text_alignment_fig01_fig02.md](C:/Users/26021/Desktop/mmrotate/output_6/figure_to_text_alignment_fig01_fig02.md)

Why this is strong:

- repaired `RE->student` and `RE->probe` rows are
  `effective_in_total_loss`
- both have `re_runtime_first_schedule_active_iter=2801`
- both have `re_runtime_first_in_total_loss_iter=2801`

Recommended wording:

The repaired RE runs resolve the earlier semantic ambiguity: both student-side
and probe-side RE can be genuinely active at runtime, although they behave
very differently in optimization.

## Conditional Claims

### 4. KD is a relatively stable auxiliary signal under a fixed teacher

Evidence:

- [fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)
- [fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png)

Why this is conditional:

- KD stays near baseline and is visually stable
- but the current evidence is still dominated by a small number of runs on one
  dataset
- it does not surpass the decoupled baseline

Safe wording:

Under a fixed teacher, KD behaves as a relatively stable auxiliary signal, but
it is not the strongest empirical contributor in the current HRSC2016 study.

### 5. Probe-side RE is more stable than student-side RE

Evidence:

- [fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)
- [fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png)
- [table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md)

Why this is conditional:

- active `RE->probe` is clearly more stable than active `RE->student`
- but the current evidence is still mainly HRSC2016 and not multi-seed
- for `KD+RE->probe`, the current probe-on row is only
  `branch_selected_no_diagnostics`

Safe wording:

In the current HRSC2016 evidence, probe-side RE is more compatible with stable
optimization than student-side RE.

### 6. Schedule choice affects stability

Evidence:

- [fig04_schedule_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig04_schedule_ablation.png)
- [fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png)

Why this is conditional:

- the standard schedule is clearly better than delayed or stop25 in the
  plotted line
- but the figure is not broad enough to justify a universal schedule rule

Safe wording:

The current schedule ablation shows that auxiliary start/stop control can
materially affect optimization stability, although the present evidence does
not justify a universal best-schedule claim.

### 7. Gate behavior matters, but the gate story is incomplete

Evidence:

- [fig05_ratio_gate_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig05_ratio_gate_ablation.png)

Why this is conditional:

- the Gaussian gate has supported evidence in the current artifact set
- the alternative gate modes are not comparably populated in the same figure

Safe wording:

The current gate artifacts support treating the ratio gate as a stability
mechanism, but they do not yet support a strong universal ranking among gate
choices.

## Unsafe Claims

### 8. RE has already been proven to improve HRSC2016 consistently

Why this is unsafe:

- active `RE->student` degrades substantially
- active `RE->probe` is stable but does not surpass decoupling
- the current results are branch-dependent and optimization-sensitive

### 9. Probe-off RE ablations already proved that RE has no value

Why this is unsafe:

- the old probe-off RE rows were inactive
- the corrected question is about active RE under different placements

### 10. KD+RE has been fairly proven inferior to decoupling in general

Why this is unsafe:

- old `KD+RE` probe-off was inactive
- repaired active `KD+RE->student` is near parity with the inactive legacy row
  but still a different semantic condition
- probe-on `KD+RE->probe` lacks equally strong runtime diagnostics

### 11. The speed figure proves pure model-only efficiency

Why this is unsafe:

- [fig06_speed_accuracy_tradeoff.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig06_speed_accuracy_tradeoff.png)
  mixes ReDet and RetinaNet-family records
- current benchmark modes are not equivalent to a bare forward microbenchmark

### 12. The dashed markers in Fig. 2 prove immediate RE effectiveness at epoch 10

Why this is unsafe:

- configured start epochs and effective runtime entry are different concepts
- repaired active runs first show schedule/in-loss effectiveness at iteration
  `2801`

## Remaining Honest Limitations

These are not blockers for the current HRSC2016 paper draft, but they must be
acknowledged.

- The current paper version is single-dataset and mostly single-run.
- The current HRSC2016 reproduction protocol keeps `val=test`.
- Some supportive figures mix detector families or have uneven diagnostic
  coverage.
- Probe-on `KD+RE->probe` is currently weaker evidence than the fully
  diagnosed repaired RE rows.

## Current Status

The paper is executable in HRSC2016-only form right now if it is framed as:

- a stability-oriented ReDet paper
- with decoupling as the strongest empirical result
- with RE as a theoretically motivated but branch-dependent auxiliary
  objective
- with runtime-aware semantics explicitly separating inactive and active RE
