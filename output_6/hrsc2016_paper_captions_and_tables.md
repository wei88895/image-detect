# HRSC2016 Paper Captions and Tables

This file contains transfer-ready table text and figure captions for the
current HRSC2016-only paper version.

## Table I

Suggested title:

**Runtime-aware main ablation on HRSC2016.**

Suggested note:

Legacy probe-off `RE` and `KD+RE` runs are listed separately only when needed
for semantic auditing. They are not fair active RE evidence because runtime
auditing identifies them as `inactive_probe_disabled`.

### Main-paper version

| Method | Decoupled | KD | RE | Probe | RE branch | RE runtime state | Best mAP | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ReDet plain | no | no | no | off | none | not requested | 0.9036 | 4.34 |
| ReDet + decoupled | yes | no | no | off | none | not requested | 0.9044 | 5.91 |
| ReDet + decoupled + KD | yes | yes | no | off | none | not requested | 0.9025 | 5.92 |
| ReDet + decoupled + RE | yes | no | yes | off | student | effective in total loss | 0.8146 | 6.88 |
| ReDet + decoupled + RE | yes | no | yes | on | probe | effective in total loss | 0.9034 | 5.32 |
| ReDet + decoupled + KD + RE | yes | yes | yes | off | student | effective in total loss | 0.9023 | 5.25 |

### Appendix version

Use:
[table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md)

This expanded table preserves the inactive legacy rows and the partially
audited probe-on `KD+RE->probe` row.

## Figure 1

Artifact:

- [fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)

Suggested caption:

**Fig. 1. Runtime-aware main ablation on HRSC2016.** Frozen teacher-student
decoupling gives the strongest and most stable empirical result. Active
probe-side RE remains close to the main baseline, whereas active student-side
RE is substantially less stable. Legacy probe-off RE runs with inactive RE are
excluded from this comparison.

Short body reference:

As shown in Fig. 1, the strongest empirical gain comes from frozen decoupling,
while active RE exhibits clear branch-dependent behavior: probe-side RE remains
close to the baseline, whereas student-side RE is much more optimization-
sensitive.

## Figure 2

Artifact:

- [fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png)

Suggested caption:

**Fig. 2. Epoch-wise mAP trajectories for the main HRSC2016 comparisons.** The
plain and decoupled baselines remain near the `0.90` regime, while the
student-branch `KD+RE` trajectory shows pronounced mid-to-late instability.
Probe-side RE remains much closer to the stable baseline regime. The dashed
markers indicate configured start epochs; effective runtime participation of RE
must still be interpreted together with runtime metadata.

Short body reference:

Figure 2 shows that the current weakness of student-branch RE is not merely a
lower terminal score, but an unstable training trajectory, whereas probe-side
RE remains much closer to the stable baseline regime.

## Figure 3

Artifact:

- [fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png)

Suggested caption:

**Fig. 3. Loss decomposition for the repaired active `KD+RE->student` run.**
The supervised term decays smoothly, while KD-, RE-, and ratio-related
components remain active across a substantial training window. This pattern is
consistent with a setting in which auxiliary terms continue to influence the
trajectory during later instability.

Short body reference:

Figure 3 does not by itself prove gradient conflict, but it shows that the
student-side active auxiliary terms remain nontrivial over a long training
window, which is consistent with the later instability observed in Fig. 2.

## Figure 4

Artifact:

- [fig04_schedule_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig04_schedule_ablation.png)

Suggested caption:

**Fig. 4. Schedule ablation for the current `KD+RE` line.** The standard
schedule outperforms the delayed and stop25 alternatives in the currently
available HRSC2016 evidence, indicating that schedule choice can materially
affect stability.

Short body reference:

The schedule ablation in Fig. 4 supports a narrow but useful conclusion:
auxiliary activation timing matters, and the currently tested delayed or early-
stop alternatives do not improve over the standard schedule in this line.

## Figure 5

Artifact:

- [fig05_ratio_gate_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig05_ratio_gate_ablation.png)

Suggested caption:

**Fig. 5. Ratio-gate ablation under the currently populated artifact set.** The
Gaussian gate yields a best mAP near `0.9013` over the available runs, whereas
the alternative gate modes are not yet comparably populated in the current
figure. The figure therefore supports gate relevance, but not a conclusive
ordering among all gate choices.

Short body reference:

Figure 5 is best read as evidence that gate behavior matters, not as final
proof that one gate has already been universally established as optimal.

## Figure 6

Artifact:

- [fig06_speed_accuracy_tradeoff.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig06_speed_accuracy_tradeoff.png)

Suggested caption:

**Fig. 6. Speed-accuracy trade-off under the repository's current benchmark
artifacts.** The scatter includes both ReDet and earlier RetinaNet-family
records and should be interpreted as supplementary context rather than a pure
model-only microbenchmark comparison.

Short body reference:

Figure 6 is included as supplementary context only. Because it mixes detector
families and uses the repository's current benchmark modes, it should not be
used to support a strong claim about pure inference efficiency.

## Figure 7

Artifact:

- [fig07_qualitative_grid.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig07_qualitative_grid.png)

Suggested caption:

**Fig. 7. Qualitative oriented detection examples on HRSC2016.** Representative
cases show that the ReDet line preserves strong oriented localization quality
on challenging ship instances. The figure is used to illustrate qualitative
behavior rather than to claim universal visual superiority of any auxiliary
mechanism.

Short body reference:

Figure 7 provides representative oriented detection cases and shows that the
current ReDet line maintains high-quality ship localization on HRSC2016.

## Supplementary Figure: Active vs. Inactive RE

Artifact:

- [fig_re_active_vs_inactive_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig_re_active_vs_inactive_compare.png)

Suggested caption:

**Supplementary Fig. S1. Active versus inactive RE under probe-off
comparison.** Legacy probe-off RE rows that were previously treated as
RE-enabled are separated from repaired active student-branch RE rows. The
comparison highlights that numerical similarity does not imply semantic
equivalence when the runtime state differs.

Short body reference:

Supplementary Fig. S1 makes the semantic correction explicit: an inactive
probe-disabled RE row is not interchangeable with a repaired active RE row,
even if some of their final numbers happen to be close.
