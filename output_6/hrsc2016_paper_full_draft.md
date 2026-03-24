# A Stability-Oriented Framework for Self-Distillation and Rotation-Equivariant Consistency in Oriented Remote-Sensing Detection

## Abstract

Oriented object detection in remote sensing requires detectors to localize and
classify targets with arbitrary orientations while remaining stable under
auxiliary supervision. This paper studies a stability-oriented framework for
HRSC2016 that combines a frozen decoupled teacher-student design, dual-view
rotation-equivariant consistency (RE), and an optional intermediate probe
branch in a ReDet-style detector. The framework is motivated by a failure mode
of shared-backbone self-distillation, where auxiliary losses can perturb the
teacher representation and turn training into a drifting-target optimization
problem. We show theoretically that explicit teacher-student decoupling removes
teacher drift exactly, while KD and RE tighten surrogate-risk bounds relative
to a fixed teacher and rotated-view risk, respectively. Empirically, the
strongest and most stable result comes from the decoupled frozen-teacher
baseline, which slightly improves over the plain ReDet baseline on HRSC2016
(`0.9044` vs. `0.9036`). Runtime-aware analysis further shows that legacy
probe-off RE configurations were inactive rather than effective, whereas
repaired active RE runs reveal clear branch-dependent behavior: probe-side RE
remains stable (`0.9034`), while student-side RE is optimization-sensitive and
does not consistently outperform the decoupled baseline (`0.8146` for active
`RE->student`, `0.9023` for active `KD+RE->student`). These results support
decoupling as the main practical gain and position RE, probe supervision,
gating, and scheduling as stability mechanisms whose effectiveness depends on
placement and optimization conditions.

## I. Introduction

Oriented object detection in remote sensing aims to localize and classify
objects whose geometry cannot be represented well by axis-aligned bounding
boxes. Ships in aerial imagery are a representative case: their poses vary
continuously, adjacent instances are densely arranged, and even a small angular
error can significantly affect overlap quality. These characteristics make
oriented detection a natural testbed for studying not only geometric modeling,
but also the stability of optimization under auxiliary objectives.

Three ideas are especially relevant in this setting. First, knowledge
distillation and self-distillation can supply richer supervision than the main
detection loss alone. Second, geometric consistency under rotation is a
principled way to regularize predictions across transformed views. Third,
intermediate supervision through a probe branch can potentially shape feature
learning earlier in the network and expose opportunities for deployment-time
early exit. In practice, however, these mechanisms interact with one another
through the detector topology and training schedule, and their joint behavior is
often less stable than their individual motivation suggests.

The practical starting point of this work was an experimental self-distillation
pipeline in which teacher, student, and auxiliary branches were entangled more
tightly than desired. This produced a concrete failure mode: once auxiliary
losses updated parameters that also affected the teacher pathway, the training
process ceased to be learning from a fixed target. Instead, the teacher itself
drifted during optimization, making the entire problem harder to reason about
both theoretically and empirically. This observation motivates the central
question of the present paper: how should self-distillation and
rotation-equivariant consistency be organized so that they remain geometrically
meaningful while preserving optimization stability?

We answer this question by studying a frozen decoupled teacher-student design
implemented in a ReDet-style detector on HRSC2016. The student receives the
standard supervised detection loss on the original image. For RE, a second
keep-shape rotated view is constructed and coupled to the original view through
a consistency objective. An optional probe branch can be attached to an
intermediate feature stage, and auxiliary objectives can be gated or scheduled
through delayed activation and stop strategies. Rather than presenting these
components as isolated engineering add-ons, we analyze them as a single
stability-oriented training system.

The contribution of this work is therefore not a claim that every auxiliary
loss improves oriented detection automatically. Instead, the main message is
more precise. Exact teacher-student decoupling changes the optimization
geometry in a favorable and analyzable way. KD and RE are theoretically
motivated, but their empirical value depends on where they are attached and how
their activation is controlled. Probe, gate, and schedule are best interpreted
as stability mechanisms rather than guaranteed accuracy boosters. The current
HRSC2016 evidence supports these claims and also clarifies which stronger
statements remain premature.

## II. Related Work

### A. Oriented Detection in Remote Sensing

Oriented detection has become standard in remote-sensing imagery because
horizontal boxes waste area, mix foreground and background, and fail to encode
pose. Modern oriented detectors improve this problem through angle
parameterization, feature alignment, rotation-aware convolutions, or dedicated
region-based designs such as ReDet. These methods primarily target geometric
representation. The present work keeps this geometric context but focuses on a
different question: how auxiliary objectives interact with optimization
stability in an already orientation-aware detector.

### B. Consistency Learning Under Rotation

Consistency learning has been widely used to encourage prediction invariance or
equivariance across perturbations. In oriented detection, rotation is not a
mere nuisance transformation but an intrinsic factor of the task, making
rotation-aware consistency especially attractive. Existing consistency-based
methods often arise in semi-supervised learning, pseudo-label refinement, or
domain generalization. By contrast, the present work studies RE as an
auxiliary objective in a fully supervised oriented detector with a fixed
teacher and explicit runtime auditing of whether the RE path is merely
configured or actually effective.

### C. Distillation and Self-Distillation for Detection

Knowledge distillation and self-distillation have been studied extensively in
classification and detection. In detection, supervision may be transferred
through logits, localization outputs, feature maps, or auxiliary branches.
However, when teacher and student are not structurally decoupled, auxiliary
losses can also contaminate the reference pathway and undermine the very notion
of teacher guidance. Our work differs by making this contamination problem
explicit, replacing it with a frozen teacher, and then analyzing how KD and RE
behave in that decoupled regime.

## III. Method

### A. Overall Training Design

The main detector in this study is a ReDet-style model with a frozen teacher
and a trainable student. The original image is used for the standard rotated
detection loss. When RE is enabled, a dual-view pipeline constructs a
keep-shape rotated image `img_phi` with the same spatial size as the original
input. This permits a rotation-equivariant consistency objective without
changing the data protocol or the final detection representation.

The training objective can be written abstractly as

`L = L_sup + lambda_kd * L_kd + lambda_re * L_re + lambda_probe * L_probe`

with optional ratio gating and start/stop schedules for the auxiliary terms.
Here `L_sup` is the main detection loss, `L_kd` denotes distillation losses,
`L_re` is the rotation-equivariant consistency loss, and `L_probe` is the
probe-head detection loss when the probe is enabled.

### B. Frozen Teacher-Student Decoupling

The core design principle is to keep the teacher fixed during optimization.
This separates the optimization target from the trainable student pathway and
removes teacher drift exactly. In practical terms, the student can still
receive teacher-derived supervision, but the teacher itself is no longer
affected by the same auxiliary gradients. This is the strongest theoretical and
empirical pillar of the method.

### C. Dual-View Rotation-Equivariant Consistency

The RE branch compares student predictions across the canonical image and the
rotated keep-shape view. The purpose is to reduce the discrepancy between
`S(R_phi x)` and the rotated transport of `S(x)`, thereby encouraging the
detector to remain consistent under image rotation. This objective has a clear
theoretical motivation, but its optimization effect depends on which branch
receives the consistency supervision.

### D. Probe Branch, Gating, and Scheduling

An optional probe branch can attach to an intermediate feature stage. The probe
serves two roles. First, it provides additional supervision at an earlier
representation level. Second, it exposes whether an intermediate branch could
serve as an early-exit candidate in future deployment-oriented work. Ratio
gating and start/stop schedules are treated as mechanisms that control when and
how strongly auxiliary gradients are allowed to influence the student.

### E. Runtime-Aware RE Semantics

One practical lesson of this project is that configuration flags alone are not
sufficient to describe whether RE is actually effective. Earlier probe-off RE
configurations could request RE while silently leaving the runtime path
inactive. To resolve this ambiguity, we distinguish the configured target
branch from the runtime-effective state and record fields such as
`re_requested`, `re_active`, `re_inactive_reason`, `re_runtime_state`,
`re_runtime_first_schedule_active_iter`, and
`re_runtime_first_in_total_loss_iter`. This runtime-aware view is essential for
fair interpretation of the ablations.

## IV. Theoretical Motivation

The mathematical note associated with this project proves the following points.
First, explicit decoupling and freezing of the teacher removes teacher drift
exactly, converting a time-varying target problem into a static-target
optimization problem. Second, under standard assumptions, KD terms tighten
explicit upper bounds on surrogate detection risk relative to a fixed teacher.
Third, RE upper-bounds rotated-view risk by the canonical-view risk plus an
equivariance defect. Fourth, probe supervision, ratio gating, and start/stop
scheduling admit local optimization interpretations rather than being purely ad
hoc heuristics.

What is not proved is equally important. The theory does not claim a universal
improvement in mAP for every dataset and every run. The link from surrogate
risk to AP or mAP remains conditional on a ranking-calibration assumption and
on the local optimization regime. This distinction matters because the current
experiments support some mechanisms much more strongly than others: decoupling
is clearly validated, whereas RE is validated at the level of mechanism and
runtime activation but not yet as a universal source of empirical gain.

## V. Experiments

### A. Experimental Setup

All experiments in this paper are based on HRSC2016. To preserve the existing
reproduction chain of the repository, the current protocol keeps the validation
and test loaders aligned to `ImageSets/test.txt`; in other words, `val=test`
for the present HRSC2016 experiments. This is not presented as an idealized
benchmark protocol, but as the fixed protocol under which the reported results
were produced and audited.

The main detector family studied here is ReDet with a self-distillation and RE
training framework built on top of the repository's experimental MMRotate
branch. The main ablations follow a 100-epoch schedule. Auxiliary schedules are
configured with `kd_start_epoch=5` and `re_start_epoch=10` in the standard
setting unless noted otherwise. Runtime-aware diagnostics are available for the
repaired active RE runs and are used to distinguish branch selection from
effective participation in the total loss.

### B. Main Results

The main results are summarized in Table I and visualized in
[fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)
and
[fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png).
The primary empirical finding is that frozen teacher-student decoupling is the
strongest and most stable improvement on HRSC2016. The decoupled baseline
reaches a best mAP of `0.9044`, slightly above the plain baseline at `0.9036`.
KD alone reaches `0.9025`, remaining competitive but below decoupling.

Once RE is interpreted with runtime-aware semantics, a more nuanced picture
emerges. The repaired probe-on `RE->probe` run reaches `0.9034`, which is
close to the main baselines and behaves stably, but still does not exceed the
decoupled baseline. The repaired probe-off `RE->student` run reaches only
`0.8146`, showing that active RE on the student branch is substantially less
stable. The repaired `KD+RE->student` run recovers to `0.9023`, but still does
not exceed decoupling. Therefore, the current main-results section supports a
strong claim about decoupling and only a conditional claim about RE.

### C. Runtime-Aware Main Ablation

The central ablation of this paper is not simply a plain on/off comparison of
KD and RE. It is a runtime-aware comparison that distinguishes inactive and
active RE semantics. The relevant records are summarized in
[table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md).

Legacy probe-off RE rows, namely `redet_decoupled_re_probe0` and
`redet_decoupled_kdre_probe0`, must no longer be interpreted as fair active RE
evidence. Both are explicitly audited as `inactive_probe_disabled`. This means
that the earlier surface-level conclusion "`RE` does not help under probe-off"
was not a fair test of active RE in the first place.

The repaired active runs resolve this semantic ambiguity. For
`redet_decoupled_re_probe0_reactive_student`,
`redet_decoupled_kdre_probe0_reactive_student`, and
`redet_decoupled_re_probe1_reactive_probe`, the branch is selected from the
beginning of training, but the RE term first becomes effective in the total
loss at global iteration `2801`. This is an important distinction: the branch
can be selected before the scheduled term is actually active. Accordingly,
`re_path_status` alone is not sufficient to prove that RE is already effective
in optimization.

### D. Optimization Behavior Across Epochs

Figure 2 provides a complementary optimization-level view. The plain and
decoupled baselines remain near the `0.90` regime throughout training. By
contrast, the active `KD+RE->student` curve exhibits pronounced mid-to-late
instability and a large drop in final performance. The same figure also shows
that probe-side `RE->probe` remains much closer to the stable baseline regime.

This observation matters because it changes the research question. The key
problem is no longer whether RE is merely present in the configuration; the key
problem is whether a specific branch placement yields a stable optimization
path. Under the current evidence, probe-side RE is clearly more compatible with
stable optimization than student-side RE.

### E. Active vs. Inactive RE

The direct comparison between legacy inactive RE and repaired active RE in the
probe-off setting is visualized in
[fig_re_active_vs_inactive_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig_re_active_vs_inactive_compare.png).
This figure highlights an essential semantic correction. For pure RE, the
inactive legacy row (`0.9039`) is not interchangeable with the active repaired
student-branch row (`0.8146`). For `KD+RE`, the inactive legacy row (`0.9022`)
and active repaired student-branch row (`0.9023`) happen to be numerically
similar, but this numerical similarity should not be mistaken for semantic
equivalence. One row is inactive; the other is active and optimized through the
student branch.

### F. Loss Decomposition

The loss decomposition for the repaired `KD+RE->student` run is shown in
[fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png).
This figure shows that the supervised term decreases smoothly, while KD, RE,
and ratio-related terms remain nontrivial across a long portion of training.
The figure does not by itself prove gradient conflict, but it is consistent
with an optimization regime in which auxiliary terms stay active while the
overall trajectory later becomes unstable. This motivates the interpretation of
gate and schedule as mechanisms for controlling auxiliary-gradient influence.

### G. Schedule and Gate Ablations

The schedule ablation in
[fig04_schedule_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig04_schedule_ablation.png)
shows that the standard schedule (`0.9023`) outperforms the delayed (`0.7785`)
and stop25 (`0.7492`) alternatives in the currently plotted line. This result
is useful as a negative control: schedule manipulation can materially affect
stability, but the current evidence does not justify a broad claim that a
single stop strategy is universally beneficial.

The ratio-gate ablation in
[fig05_ratio_gate_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig05_ratio_gate_ablation.png)
shows only one supported bar in the current artifact set, namely the Gaussian
gate at approximately `0.9013` with `n=3`. Because the alternative gate modes
do not yet have comparable populated evidence in the same figure, the current
paper should not claim that the Gaussian gate has been conclusively proven
superior. The honest reading is narrower: gate choice can matter, but the main
validated role of the gate at present is as a stability mechanism rather than a
fully settled accuracy improvement module.

### H. Speed-Accuracy Trade-off

The speed-accuracy scatter in
[fig06_speed_accuracy_tradeoff.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig06_speed_accuracy_tradeoff.png)
contains both ReDet and older RetinaNet-family records. For the current ReDet
paper, this figure is best treated as supplementary context rather than a main
claim figure. The plotted speed values are also tied to the repository's
current benchmark modes rather than a pure microbenchmark of bare forward
passes. Therefore, the safe claim is limited: the current ReDet variants remain
in a broadly similar operating range, but the figure should not be over-sold as
a definitive model-only efficiency comparison.

### I. Qualitative Analysis

Qualitative examples are shown in
[fig07_qualitative_grid.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig07_qualitative_grid.png)
and the individual case figures in
[paper_report_figures](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures).
These examples illustrate that both ReDet and the earlier RetinaNet line can
produce accurate oriented boxes on representative ship instances. For the
current paper, the qualitative section should be used conservatively: it can
demonstrate that the ReDet line preserves strong oriented localization quality,
but it should not be used to claim that RE consistently improves every visual
case.

## VI. Discussion

Three conclusions are presently well supported. First, frozen decoupling is the
clearest practical gain of the framework. It is supported by both the
theoretical teacher-drift argument and the strongest empirical result on
HRSC2016. Second, KD is compatible with this fixed-teacher setup and provides a
reasonably stable auxiliary supervision signal, but it is not the main source
of improvement in the current single-dataset evidence. Third, RE has a clear
theoretical motivation and now has runtime-audited active implementations, but
its empirical value depends heavily on branch placement and optimization
stability.

This leads to an important self-correction in the experimental narrative.
Earlier probe-off RE results looked numerically similar to the main baselines,
but they were later shown to be inactive under probe-disabled semantics.
Therefore, the old conclusion that RE had already been fairly tested and found
unhelpful can no longer be maintained. The corrected interpretation is more
subtle: active RE on the student branch is real, but currently unstable; active
RE on the probe branch is much more stable, but still does not surpass the
decoupled baseline in the current HRSC2016 evidence.

Probe, gate, and schedule should therefore be written as stability mechanisms.
Their current value is not that they are already proven to raise mAP in a
monotonic way, but that they expose and shape the optimization regime in which
auxiliary losses operate. This framing is more faithful to both the
mathematical analysis and the empirical evidence.

The present work also has limitations. It is currently based on a single
dataset protocol and mainly on single-run evidence within HRSC2016. The
validation and test loaders share the same split in the current reproduction
chain. Some figures, especially speed and gate comparisons, include either
mixed-family records or incomplete baselines. These limitations do not erase
the value of the paper, but they do define the correct strength of its claims.

## VII. Conclusion

This paper studies a stability-oriented framework for integrating
self-distillation and rotation-equivariant consistency into oriented remote-
sensing detection on HRSC2016. The strongest conclusion is that frozen
teacher-student decoupling removes a harmful source of teacher contamination
and yields the most reliable empirical improvement in the current ReDet line.
KD remains a compatible auxiliary signal under a fixed teacher. RE is
theoretically well motivated and now runtime-audited, but its empirical benefit
depends on branch placement and optimization stability: probe-side RE is
stable, whereas student-side RE is currently unstable and does not consistently
surpass the decoupled baseline. Consequently, the paper's strongest practical
message is not that every auxiliary mechanism increases mAP, but that stable
organization of teacher, student, and auxiliary objectives is the key to making
these mechanisms analyzable and usable.

## Main Contributions

1. We formulate a unified ReDet-based training framework for oriented remote-
   sensing detection that combines frozen teacher-student decoupling, dual-view
   RE, and optional probe supervision.
2. We identify teacher contamination in shared-backbone self-distillation as a
   concrete source of instability and replace it with an explicitly frozen
   decoupled teacher pathway.
3. We introduce runtime-aware RE semantics that distinguish configured RE from
   effective RE, thereby separating legacy inactive probe-off settings from
   repaired active student-branch and probe-branch runs.
4. We show on HRSC2016 that the strongest practical gain comes from
   decoupling, while RE remains a branch-dependent and optimization-sensitive
   auxiliary mechanism rather than a universally validated source of mAP
   improvement.
