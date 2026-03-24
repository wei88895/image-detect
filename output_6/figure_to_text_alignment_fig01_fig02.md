# Figure-to-Text Alignment for Fig01 and Fig02

This note aligns the two main paper figures with the runtime-aware RE fields
already exported in `output_6`. The goal is to make explicit which claims are
supported directly by the figure and which claims require runtime metadata to
remain technically honest.

Figures:

- [fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)
- [fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png)

Runtime summary anchor:

- [table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md)

## Fig. 1

Figure:

- [fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)

### What the figure itself supports

- The decoupled baseline is the strongest main result among the plotted rows:
  `0.9044`, slightly above plain `0.9036`.
- KD alone does not exceed the decoupled baseline: `0.9025`.
- Active `RE->student` with probe off is substantially worse: `0.8146`.
- Active `RE->probe` with probe on is much more stable numerically than
  `RE->student`, reaching `0.9034`.
- Active `KD+RE->student` recovers from the severe degradation of pure
  `RE->student`, but still remains below decoupled: `0.9023`.

### What the figure does not show by itself

- Whether RE is merely configured or actually active at runtime.
- Whether a plotted RE row is a repaired active run or a legacy inactive run.
- Whether the RE loss entered the total loss immediately at the configured
  `re_start_epoch`, or only later in the actual runtime trace.

### Runtime fields needed to interpret the figure correctly

- `redet_decoupled_re_probe0_reactive_student`:
  `re_runtime_state=effective_in_total_loss`,
  `re_runtime_selected_branch=student`,
  `re_runtime_first_schedule_active_iter=2801`,
  `re_runtime_first_in_total_loss_iter=2801`
- `redet_decoupled_re_probe1_reactive_probe`:
  `re_runtime_state=effective_in_total_loss`,
  `re_runtime_selected_branch=probe`,
  `re_runtime_first_schedule_active_iter=2801`,
  `re_runtime_first_in_total_loss_iter=2801`
- `redet_decoupled_kdre_probe0_reactive_student`:
  `re_runtime_state=effective_in_total_loss`,
  `re_runtime_selected_branch=student`,
  `re_runtime_first_schedule_active_iter=2801`,
  `re_runtime_first_in_total_loss_iter=2801`
- Legacy probe-off rows that must not be confused with the bars in Fig. 1:
  `redet_decoupled_re_probe0` and `redet_decoupled_kdre_probe0` are
  `re_runtime_state=inactive_probe_disabled`

### Safe caption text

Figure 1 compares the main HRSC2016 ReDet ablations under probe-off and
probe-on settings using runtime-aware active RE runs. Frozen decoupling gives
the strongest and most stable result. Active probe-side RE remains close to
the baseline, whereas active student-side RE is substantially less stable.
Legacy probe-off RE runs with inactive RE are excluded from this comparison.

### Safe body paragraph

As shown in Fig. 1, the clearest empirical gain comes from frozen teacher-
student decoupling, which slightly improves the plain ReDet baseline
(`0.9044` vs. `0.9036`). KD alone remains competitive but does not surpass
the decoupled baseline (`0.9025`). Under runtime-audited active RE
semantics, branch placement matters: the repaired probe-on `RE->probe` run
stays near the main baselines (`0.9034`), whereas the repaired probe-off
`RE->student` run degrades sharply (`0.8146`). The repaired
`KD+RE->student` run partially recovers this degradation (`0.9023`) but
still does not exceed decoupling.

### Unsafe readings to avoid

- Do not say that Fig. 1 proves "RE has no benefit" in general.
- Do not say that the old probe-off RE result is fair active RE evidence.
- Do not say that RE was necessarily active from the beginning of training
  just because the bar corresponds to a repaired active run.

## Fig. 2

Figure:

- [fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png)

The figure contains three panels. Read them as optimization-behavior panels,
not as standalone runtime-semantics proof.

## Fig. 2 Left Panel

Panel title:

- `plain vs decoupled vs kd+re`

### What the panel itself supports

- Plain and decoupled remain near `0.90` throughout training and finish
  stably.
- The plotted `KD+RE->student` curve has strong mid-to-late instability and
  ends far below its earlier best value.
- The decoupled baseline is not merely slightly better at the best epoch; it
  is also much more stable over the full training trajectory than the plotted
  active `KD+RE->student` run.

### Runtime fields that explain the panel

- `redet_decoupled_kdre_probe0_reactive_student` is not a legacy inactive RE
  row; it is a repaired active row with:
  `re_runtime_state=effective_in_total_loss`,
  `re_runtime_selected_branch=student`,
  `re_runtime_first_schedule_active_iter=2801`,
  `re_runtime_first_in_total_loss_iter=2801`

### Safe body paragraph

The left panel of Fig. 2 shows that the main empirical advantage of the
decoupled baseline is not only its best-epoch score but also its training
stability. Both the plain and decoupled runs remain near the `0.90` regime,
whereas the repaired `KD+RE->student` run exhibits large fluctuations and a
substantial late-stage degradation. Runtime metadata confirms that this is an
active RE run rather than a legacy probe-disabled configuration, so the
observed drop should be interpreted as optimization instability under the
student-branch RE placement.

## Fig. 2 Middle Panel

Panel title:

- `kd vs re vs kd+re`

### What the panel itself supports

- KD alone stays close to `0.90` and behaves stably.
- Probe-on `RE->probe` also stays close to `0.90` and is visually much more
  stable than `KD+RE->student`.
- The contrast between the stable `RE->probe` curve and the unstable
  `KD+RE->student` curve supports a branch-placement explanation, not a
  simple "RE on/off" explanation.

### Runtime fields that explain the panel

- `redet_decoupled_re_probe1_reactive_probe`:
  `re_runtime_state=effective_in_total_loss`,
  `re_runtime_selected_branch=probe`,
  `re_runtime_first_schedule_active_iter=2801`,
  `re_runtime_first_in_total_loss_iter=2801`
- `redet_decoupled_kdre_probe0_reactive_student`:
  `re_runtime_state=effective_in_total_loss`,
  `re_runtime_selected_branch=student`,
  `re_runtime_first_schedule_active_iter=2801`,
  `re_runtime_first_in_total_loss_iter=2801`

### Safe body paragraph

The middle panel of Fig. 2 further shows that the present question is not
whether RE exists in the configuration, but how it is attached to the model.
Both KD and repaired `RE->probe` remain close to the baseline regime, whereas
repaired `KD+RE->student` becomes unstable in the middle and late stages.
Together with the runtime fields, this supports a branch-dependent
interpretation: probe-side RE is presently more compatible with stable
optimization than student-side RE.

## Fig. 2 Right Panel

Panel title:

- `probe off vs probe on`

### What the panel itself supports

- The probe-off student-branch `KD+RE` trajectory is visibly unstable.
- The probe-on `KD+RE` trajectory stays near `0.90` and is visually much
  more stable.
- Therefore, probe-on and probe-off do not behave equivalently under the same
  high-level `KD+RE` label.

### What must be said carefully

- The probe-off curve is supported by repaired runtime diagnostics:
  `redet_decoupled_kdre_probe0_reactive_student` is
  `re_runtime_state=effective_in_total_loss`.
- The probe-on `KD+RE` curve currently comes from
  `redet_decouple_kdre_probe1_retry_20260317_143908`, whose runtime state is
  `branch_selected_no_diagnostics`.
- Therefore, the right panel can safely support a training-trajectory
  contrast, but not the stronger claim that both sides are equally well
  audited active RE runs.

### Safe body paragraph

The right panel of Fig. 2 suggests that probe-on and probe-off `KD+RE`
training behave differently even when they share the same high-level method
label. The probe-off student-branch trajectory is unstable, whereas the
probe-on trajectory remains near the baseline regime. However, the strength
of runtime evidence differs across the two sides: the probe-off row is a
fully diagnosed repaired active RE run, while the current probe-on `KD+RE`
row is only confirmed as branch-selected rather than diagnosed through the
same complete runtime trace. This panel should therefore be used as
supportive evidence for branch/path differences, not as the sole proof of
full runtime symmetry between probe-off and probe-on `KD+RE`.

## Dashed Schedule Markers in Fig. 2

The dashed vertical markers indicate configured `kd_start_epoch=5` and
`re_start_epoch=10`. These markers should be described as schedule settings,
not as proof that the RE term was already contributing non-zero gradients at
those exact epochs. For the repaired active runs with diagnostics, the
runtime fields show:

- `re_runtime_first_branch_selected_iter=1`
- `re_runtime_first_schedule_active_iter=2801`
- `re_runtime_first_in_total_loss_iter=2801`
- `re_runtime_first_grad_nonzero_iter=2801`

Accordingly, the safe interpretation is:

- branch selection exists from the start
- effective scheduled RE enters optimization later
- later instability in the student-branch curves is therefore not evidence of
  inactive RE, but evidence of an active-yet-unstable optimization path

## One-Paragraph Figure Pair Reading

Figures 1 and 2 together support a more precise experimental narrative than
the earlier probe-off-only reading. Figure 1 provides the high-level ranking:
decoupling is the strongest result, KD is competitive but not superior, and
active RE behaves very differently depending on branch placement. Figure 2
adds the optimization view: the main weakness of `RE->student` is not merely
a lower terminal score, but a visibly unstable mid-to-late training
trajectory. Runtime metadata then closes the semantic gap by showing that the
repaired student-branch and probe-branch RE runs are genuinely active, while
the earlier legacy probe-off RE configurations were inactive. This combined
reading supports the paper's strongest claim on decoupling and a more
conditional claim on RE.

## Sentence Bank

Use these directly if needed.

### For Fig. 1

Figure 1 should be read as a runtime-aware main ablation rather than a
configuration-only comparison. Under this interpretation, decoupling remains
the strongest empirical result, while active RE exhibits clear
branch-dependent behavior: probe-side RE is relatively stable, whereas
student-side RE is much more optimization-sensitive.

### For Fig. 2

Figure 2 shows that the key issue in the repaired RE runs is no longer
whether RE is active, but whether the chosen branch placement yields a stable
training trajectory. The student-branch curves exhibit pronounced mid-to-late
instability, whereas the probe-branch curve remains close to the baseline
regime.

### For the runtime bridge

The figure-level trends must be interpreted together with runtime metadata.
In the repaired runs, branch selection is present from the beginning of
training, but the scheduled RE term first enters the total loss and produces
non-zero gradients at global iteration `2801`; therefore, `re_path_status`
alone is insufficient to establish effective RE.
