# A Stability-Oriented Framework for Self-Distillation and Rotation-Equivariant Consistency in Oriented Remote-Sensing Detection

First Author, Student Member, IEEE, Second Author, Member, IEEE, and Third Author, Senior Member, IEEE

Manuscript received Month DD, YYYY; revised Month DD, YYYY.

First Author and Second Author are with [Affiliation placeholder].

Third Author is with [Affiliation placeholder].

Corresponding author: [Name placeholder].

## Abstract

Oriented object detection in remote sensing requires detectors to localize and
classify targets under arbitrary rotations while remaining stable under
auxiliary supervision. This paper presents a stability-oriented framework that
combines a frozen decoupled teacher-student design, dual-view
rotation-equivariant consistency (RE), and an optional intermediate probe
branch in a unified oriented detector. The framework is motivated by a failure
mode observed in shared-backbone self-distillation, where auxiliary losses can
perturb the teacher representation and turn training into a drifting-target
optimization problem. We show theoretically that explicit teacher-student
decoupling removes teacher drift exactly, that distillation tightens
surrogate-risk bounds relative to a fixed teacher, and that RE reduces an upper
bound on rotated-view risk. Probe supervision, ratio gating, and auxiliary
start/stop schedules are further interpreted as stability mechanisms that shape
optimization rather than as isolated heuristics. Empirically, the current
HRSC2016 evidence shows that the strongest and most stable gain comes from the
decoupled frozen-teacher baseline, which slightly improves over plain ReDet
(`0.9044` vs. `0.9036`). Runtime-aware analysis further reveals that legacy
probe-off RE configurations were inactive rather than effective, whereas
repaired active RE runs exhibit clear branch-dependent behavior: probe-side RE
remains stable (`0.9034`), while student-side RE is optimization-sensitive and
does not consistently outperform the decoupled baseline (`0.8146` for active
`RE->student`, `0.9023` for active `KD+RE->student`). The sections for two
additional datasets are intentionally left blank in this draft and will be
filled after the corresponding experiments are completed. The present evidence
therefore supports decoupling as the strongest practical contribution and
positions RE as a theoretically motivated but branch- and optimization-
dependent auxiliary objective.

## Index Terms

Oriented object detection, remote sensing, self-distillation, knowledge
distillation, rotation-equivariant consistency, training stability.

## I. Introduction

Oriented object detection in remote sensing aims to localize and classify
targets whose geometry cannot be represented adequately by horizontal boxes.
Ships, aircraft, and vehicles in aerial imagery often exhibit arbitrary
orientation, large aspect ratio variation, and dense spatial arrangement,
making both geometric modeling and optimization stability important. A detector
for this task must not only predict category and location, but must also remain
robust to substantial rotational variation in the image plane.

Three ideas are especially relevant in this setting. First, self-distillation
and teacher-guided distillation can provide supervisory signals richer than the
main detection loss alone. Second, transformed-view consistency is a natural
mechanism for constraining prediction behavior under geometric perturbation.
Third, intermediate supervision through a probe branch can influence earlier
representations and expose opportunities for deployment-time early exit. In
practice, however, these mechanisms do not behave independently. They interact
through the detector topology, the gradient path, and the temporal schedule of
auxiliary losses.

The starting point of this work was a practical failure mode rather than an
abstract design preference. In early shared-backbone self-distillation routes,
teacher, student, and auxiliary branches were not sufficiently decoupled. As a
result, auxiliary objectives such as distillation and geometric consistency
could indirectly perturb the same parameters that defined the teacher pathway.
Once this happened, the supposed teacher ceased to be a stable reference and
the optimization problem became one of learning from a drifting target. This
observation motivates the central question of the paper: how should
self-distillation and rotation-equivariant consistency be organized so that
they remain principled and geometrically meaningful without destabilizing the
optimization process?

To answer this question, we study a stability-oriented framework centered on a
frozen teacher and a trainable student in a ReDet-style detector. The teacher
is kept fixed throughout training, the student receives standard supervision on
the canonical image, and a dual-view keep-shape rotated image is used to impose
rotation-equivariant consistency. An optional probe head is attached to an
intermediate feature stage, and the influence of auxiliary objectives is
controlled through ratio gating and delayed or truncated schedules. Rather than
claiming that any single auxiliary loss universally increases mAP, we analyze
how these components change the optimization geometry and when they are
empirically beneficial.

The contribution of the present draft is therefore twofold. At the theory
level, it assembles a mathematically coherent explanation for why decoupling,
distillation, RE, probe supervision, gating, and scheduling can improve the
training problem under explicit assumptions. At the experiment level, it
provides a runtime-aware interpretation of HRSC2016 results that separates
configured RE from effective RE and thereby corrects an earlier ambiguity in
the probe-off ablations. The remaining two datasets are intentionally left
blank in this version so that the full cross-dataset section can be filled
after their experiments are completed.

## A. Main Contributions

1. We formulate a unified framework for fully supervised oriented remote-
   sensing detection that integrates frozen teacher-student decoupling,
   dual-view RE, and optional intermediate probe supervision into a single
   detector pipeline.
2. We identify teacher contamination in shared-backbone self-distillation as a
   concrete source of instability and address it through explicit decoupling
   and freezing of the teacher pathway.
3. We provide a stability-oriented theoretical analysis showing that
   decoupling removes teacher drift exactly, KD and RE tighten surrogate-risk
   bounds, probe supervision adds a positive-semidefinite curvature term under
   a local Gauss-Newton view, ratio gating reduces auxiliary-gradient second
   moment, and delayed activation admits a bang-bang interpretation under
   gradient alignment.
4. We introduce runtime-aware RE auditing that distinguishes configured RE
   from effective RE, allowing legacy inactive probe-off settings to be
   separated from repaired active student-branch and probe-branch runs.
5. We complete the HRSC2016 experimental section in a form consistent with the
   theoretical claims, while leaving the additional two datasets explicitly
   blank for later completion rather than over-claiming unfinished evidence.

## II. Related Work

### A. Oriented Object Detection in Remote Sensing

Remote-sensing object detection has evolved from horizontal detection toward
oriented detection in order to better represent arbitrarily rotated targets.
Compared with horizontal boxes, oriented boxes capture object pose more
precisely and reduce background redundancy. Modern oriented detectors improve
the task through angle parameterization, feature alignment, rotation-aware
architectures, and oriented region-based pipelines such as ReDet. These works
show that detector topology matters substantially in oriented detection, and
this observation is directly relevant to the present study because auxiliary
objectives do not act independently of the underlying architecture.

### B. Consistency Learning for Oriented Detection

Consistency learning has been widely used to encourage prediction invariance or
equivariance across perturbations. In oriented detection, rotation is an
intrinsic property of the task rather than a nuisance transformation. Prior
work has used rotation-aware consistency in semi-supervised learning, pseudo-
label refinement, and domain generalization. The present work differs in that
it studies dual-view RE inside a fully supervised oriented detector with a
frozen teacher-student design and explicit runtime auditing of whether RE is
actually effective.

### C. Knowledge Distillation and Self-Distillation for Detection

Knowledge distillation has been widely studied in detection through logit,
feature, localization, and auxiliary-head supervision. Related lines on self-
distillation often rely on internal teacher-like branches or multi-head
architectures. However, these approaches may still suffer from a shared-target
instability if the teacher representation is not structurally isolated from the
gradients it is supposed to supervise. Our work highlights this instability and
uses explicit teacher freezing and decoupling to remove it.

### D. Position of This Work

The present paper does not simply add another auxiliary loss to an oriented
detector. Instead, it reorganizes self-distillation, RE, probe supervision,
gating, and schedule control into a single stability-oriented framework. It is
therefore complementary to prior work on oriented detection, consistency
learning, and distillation, while focusing more explicitly on optimization
well-posedness and runtime semantics.

## III. Methodology

### A. Overview

We consider fully supervised oriented detection on a dataset of aerial images
with oriented labels

`y = (c, b),  b = (x_c, y_c, w, h, theta)`

where `c` is class and `b` is the oriented box parameterization. The framework
contains four ingredients:

1. a frozen teacher branch,
2. a trainable student branch,
3. a dual-view keep-shape rotated image for RE,
4. an optional intermediate probe branch.

The original image view is used for standard supervision. The teacher processes
the canonical view and produces stable targets for KD. The student processes
both the canonical and rotated views. The rotated view is generated through a
keep-shape rotation transform so that it can be integrated into the existing
oriented detection pipeline without changing the input canvas size or the data
protocol.

### B. Frozen Teacher-Student Decoupling

Let `T` denote the teacher detector and `S` the student detector. In contrast
to shared-backbone self-distillation, we explicitly decouple the two pathways
and freeze the teacher parameters throughout training. The student is the only
branch that absorbs supervision, distillation, and geometric consistency
gradients. This structural separation is the key step that converts the problem
from a drifting-target optimization into a static-target one.

### C. Dual-View Keep-Shape Rotation

For each original image `x`, we generate an auxiliary rotated view

`x_phi = R_phi(x)`

where the transformation preserves the spatial canvas size. The corresponding
oriented annotations are transported accordingly to obtain `y_phi`. The
keep-shape design is important because it preserves compatibility with the
existing detection pipeline while still allowing one-to-one correspondence
between the original and rotated views.

### D. Supervised and Distillation Objectives

On the original student view, we apply the standard oriented detection loss

`L_sup = L_det(S(x), y)`.

Teacher-guided supervision is written as

`L_KD = lambda_c * L_cls + lambda_b * L_box + lambda_theta * L_ang + lambda_f * L_feat`

where the components denote classification, box, angle, and feature-level
distillation. The purpose is to pull the student toward a fixed and informative
teacher, not toward a moving branch whose own representation is simultaneously
altered by auxiliary gradients.

### E. Rotation-Equivariant Consistency Objective

The RE loss is defined abstractly as

`L_RE = d(S(R_phi x), T_phi S(x))`

where `d(.,.)` is a distance in prediction or feature space and `T_phi` denotes
the transport induced by the rotation. Intuitively, predicting on the rotated
view should be compatible with predicting on the original view and then
transporting the prediction by the same geometry.

### F. Intermediate Probe Branch

To regularize intermediate student representations, we attach a lightweight
probe head to an earlier feature level. If `h_S(x)` denotes the selected
student feature, the probe prediction is

`y_hat_P = P(h_S(x))`

with auxiliary loss

`L_probe = L_det(y_hat_P, y)`.

The probe plays two roles. During training, it provides additional supervision
on earlier features. During analysis, it exposes whether intermediate
representations are already predictive and therefore potentially relevant to
early-exit or teacher-student decoupling studies.

### G. Ratio Gating

To stabilize auxiliary objectives, we optionally modulate selected KD or RE
terms by a bounded gate

`w(z) in [0,1]`

where `z` is a normalized discrepancy statistic. In the default Gaussian form,

`w(z) = exp(- z^2 / 2)`.

This interpretation is intentionally conservative: the gate is treated as an
outlier suppressor that reduces harmful tail behavior in auxiliary supervision,
not as a universally superior accuracy mechanism.

### H. Schedule Control

The usefulness of KD and RE depends on training stage. If auxiliary objectives
are activated too early, they may conflict with immature student features. If
kept too long, they may interfere with task-specific refinement. We therefore
write the total objective as

`L = L_sup + alpha_KD(e) * L_KD + alpha_RE(e) * L_RE + beta * L_probe`

where the schedule coefficients can encode delayed start, truncated stop, or
constant activation.

### I. Runtime-Aware RE Semantics

A key practical lesson of this project is that configuration flags are not
sufficient to describe RE behavior. Earlier probe-off configurations could
request RE while leaving the runtime path effectively inactive. To correct this
ambiguity, we explicitly record:

- `re_target_branch`,
- `re_requested`,
- `re_active`,
- `re_inactive_reason`,
- `re_runtime_state`,
- `re_runtime_first_schedule_active_iter`,
- `re_runtime_first_in_total_loss_iter`,
- `re_runtime_first_grad_nonzero_iter`.

This runtime-aware distinction is necessary for fair interpretation of the
experiments.

## IV. Theoretical Motivation

This section summarizes the strongest mathematically honest claims established
in the accompanying theoretical note.

### A. Shared-Backbone Self-Distillation Can Be Ill-Posed

In a shared-backbone formulation, the teacher output still depends on the same
parameters that are updated by supervision, distillation, and consistency. As a
result, one gradient step can perturb the teacher representation itself. This
formalizes the drifting-target issue and explains why a shared-path teacher is
not a stable reference.

### B. Exact Elimination of Teacher Drift

Theorem 1 in the mathematical note states that if the teacher parameters are
frozen, then teacher drift is eliminated exactly for every iteration and every
input. This is not an asymptotic or heuristic statement. It is the strongest
and cleanest theoretical reason for preferring the decoupled frozen-teacher
formulation.

### C. Distillation Tightens Surrogate-Risk Bounds

Theorem 2 states that under standard assumptions, the student surrogate risk is
upper-bounded by the fixed-teacher risk plus explicit distillation mismatch
terms. Classification, box, angle, and feature-level distillation each tighten
the student toward a stronger fixed predictor. This does not prove universal
mAP improvement, but it does provide a direct and interpretable risk-bound
benefit.

### D. RE Tightens a Rotated-View Risk Bound

Theorem 3 shows that the rotated-view risk is upper-bounded by the canonical-
view risk plus an equivariance defect. Therefore, minimizing RE reduces not
only a transformed-view consistency error, but also an explicit upper bound on
the rotated-view task risk. Proposition 4 further explains why a more
equivariant architecture may admit a tighter RE-induced bound without claiming
that one architecture must dominate another on every dataset.

### E. Probe, Gate, and Schedule as Optimization Mechanisms

Proposition 5 shows that probe supervision adds a positive-semidefinite
curvature term under a local Gauss-Newton approximation, giving a principled
reason why probe supervision can improve optimization geometry. Proposition 6
shows that a bounded gate reduces the second moment of auxiliary gradients,
supporting the interpretation of the gate as an outlier suppressor. Theorem 4
shows that under a gradient-alignment model, on/off scheduling admits a bang-
bang optimality rule, which explains delayed start and stop-style strategies in
a mathematically coherent way.

### F. What Is and Is Not Proved

The theory supports a mechanism-level story, not a universal mAP theorem.
Theorem 5 provides a composite surrogate-risk bound, and Theorem 6 together
with Corollary 1 yields a conditional AP improvement statement under a ranking-
calibration assumption. Importantly, the mathematical note explicitly states
that:

- there is no universal theorem that the method must improve mAP on every
  dataset or every run,
- there is no theorem that the Gaussian gate must dominate all simpler gates,
- there is no theorem that a specific stop epoch is globally optimal.

This boundary is central to the present draft. The experiments are therefore
written to support the strongest truthful claims rather than stronger but
unjustified ones.

## V. Experiments

### A. Experimental Setup

The present draft completes the HRSC2016 experimental line and intentionally
leaves two additional datasets blank for later insertion. All HRSC2016 results
reported here follow the current repository protocol, where validation and test
both use `ImageSets/test.txt`. This is preserved for reproducibility with the
existing experimental chain and is not silently changed in this draft.

The main detector family is ReDet with a frozen teacher, a trainable student,
optional probe supervision, KD, RE, ratio gating, and auxiliary schedules.
Unless otherwise stated, the main HRSC2016 ablations use a 100-epoch schedule
with `kd_start_epoch=5` and `re_start_epoch=10` in the standard setting.
Runtime-aware diagnostics are used whenever available to distinguish branch
selection from actual participation of RE in the total loss.

### B. Main Results on HRSC2016

The main results are summarized in
[table01_redet_main_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table01_redet_main_ablation.md)
and
[table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md),
and visualized in
[fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)
and
[fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png).

The strongest empirical result is the decoupled baseline, which reaches
`0.9044`, slightly above the plain ReDet baseline at `0.9036`. KD alone
reaches `0.9025`, remaining close to the baseline regime but below decoupling.
These results support the main practical claim of the paper: frozen teacher-
student decoupling removes a harmful source of instability and provides the
most reliable improvement in the current HRSC2016 line.

Once RE is interpreted with runtime-aware semantics, the behavior becomes more
conditional. The repaired probe-on `RE->probe` run reaches `0.9034` and stays
close to the stable baseline regime. The repaired probe-off `RE->student` run
reaches only `0.8146`, showing clear instability under student-side placement.
The repaired `KD+RE->student` run partially recovers to `0.9023`, but still
does not exceed the decoupled baseline. Therefore, the current main-results
section supports RE as a theoretically motivated but branch-dependent auxiliary
objective rather than as a universally beneficial accuracy mechanism.

### C. Runtime-Aware Interpretation of RE on HRSC2016

The runtime-aware semantics are essential for interpreting the RE results
correctly. Legacy probe-off rows `redet_decoupled_re_probe0` and
`redet_decoupled_kdre_probe0` were previously read as RE-enabled runs, but they
are now explicitly audited as `inactive_probe_disabled`. Therefore, they must
not be treated as fair active RE evidence.

The repaired runs change this picture. For
`redet_decoupled_re_probe0_reactive_student`,
`redet_decoupled_kdre_probe0_reactive_student`, and
`redet_decoupled_re_probe1_reactive_probe`, the branch is selected from the
beginning of training, yet the RE term first becomes effective in the total
loss at global iteration `2801`. This distinction matters because
`re_path_status` alone cannot prove that RE is already effective. The active
and inactive RE comparison is visualized in
[fig_re_active_vs_inactive_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig_re_active_vs_inactive_compare.png).

### D. Ablation Studies on HRSC2016

#### 1. Decoupling

Comparing the plain and decoupled baselines shows that frozen separation of the
teacher and student provides the most reliable improvement among the main
variants. This directly matches the theoretical teacher-drift argument and is
also supported by the epoch-wise stability shown in Fig. 2.

#### 2. KD

Under a fixed teacher, KD remains a relatively stable auxiliary signal and
stays near the baseline regime. However, it does not surpass the decoupled
baseline in the current HRSC2016 evidence, so it should be written as a
supportive but not dominant mechanism.

#### 3. RE and Branch Placement

The repaired RE results show that branch placement is critical. Probe-side RE
is stable but does not exceed decoupling; student-side RE is active but much
less stable. This changes the earlier research question from "Does RE exist in
configuration?" to "Does a given RE placement produce stable optimization?"

#### 4. Schedule

The schedule ablation in
[fig04_schedule_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig04_schedule_ablation.png)
shows that the standard schedule (`0.9023`) outperforms the delayed (`0.7785`)
and stop25 (`0.7492`) alternatives in the currently plotted line. This supports
the narrower conclusion that auxiliary timing matters, without implying that a
single schedule is universally optimal.

#### 5. Gate

The ratio-gate ablation in
[fig05_ratio_gate_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig05_ratio_gate_ablation.png)
currently contains a supported Gaussian-gate result near `0.9013` with `n=3`,
while the alternative gate modes are not comparably populated. The current
paper should therefore treat gate results as evidence that gate behavior
matters, but not as definitive proof that one gate has already been
universally established as best.

### E. Qualitative Analysis on HRSC2016

Representative oriented detections are shown in
[fig07_qualitative_grid.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig07_qualitative_grid.png).
These examples show that the ReDet line maintains strong localization quality
on challenging ship instances. The qualitative section is included as
illustration and error analysis, not as proof that RE or any other auxiliary
component consistently dominates across all cases.

### F. Dataset II: Results to Be Added

This subsection is intentionally left blank in the current draft.

Planned content after experiments are completed:

- dataset protocol and split note,
- main comparison table,
- runtime-aware RE interpretation,
- ablation summary,
- figure references.

### G. Dataset III: Results to Be Added

This subsection is intentionally left blank in the current draft.

Planned content after experiments are completed:

- dataset protocol and split note,
- main comparison table,
- runtime-aware RE interpretation,
- ablation summary,
- figure references.

### H. Discussion Across Datasets

This subsection is intentionally left partially blank in the current draft.

Current text that is already supported:

The HRSC2016 evidence strongly supports decoupling as the most reliable
practical gain and supports a runtime-aware, conditional interpretation of RE.
The cross-dataset generalization of this conclusion will be filled after the
remaining two datasets are completed.

Text intentionally deferred until other datasets are available:

- whether the same branch-dependent RE behavior persists across datasets,
- whether gate and schedule effects are consistent beyond HRSC2016,
- whether the decoupling margin remains equally stable on the other datasets.

## VI. Discussion

The present draft supports three principal conclusions. First, decoupling is
the strongest practical contribution of the framework. It is supported by exact
teacher-drift elimination in theory and by the strongest and most stable result
on HRSC2016 in practice. Second, KD is compatible with the fixed-teacher regime
and behaves as a relatively stable auxiliary signal, but is not the dominant
source of gain in the current evidence. Third, RE is theoretically motivated
and now runtime-audited, yet its empirical benefit depends strongly on branch
placement and optimization stability.

This also implies a necessary self-correction. The earlier probe-off RE
conclusion cannot be carried forward in its old form because the relevant runs
were not fair active RE experiments. After repairing the semantics, the RE
question becomes more informative: probe-side RE is stable, student-side RE is
active but unstable, and therefore the value of RE lies currently in mechanism
validation and branchwise diagnosis rather than in a universal mAP gain claim.

The framework should therefore be written in stability-oriented terms.
Decoupling changes the well-posedness of the training problem. KD and RE are
auxiliary objectives whose usefulness depends on alignment with the main task.
Probe, gate, and schedule are tools for shaping this auxiliary optimization
regime. This framing is both mathematically stronger and empirically more
honest than presenting every auxiliary component as already proven to improve
accuracy.

## VII. Conclusion

This paper studies a stability-oriented framework for integrating
self-distillation and rotation-equivariant consistency into oriented remote-
sensing detection. The core idea is to convert shared-backbone drifting-target
training into a frozen teacher-student optimization while using dual-view RE,
probe supervision, ratio gating, and schedule control to shape auxiliary
optimization. The strongest completed empirical result in the current draft is
on HRSC2016, where frozen decoupling provides the most reliable gain and
runtime-aware auditing shows that RE must be interpreted conditionally rather
than universally. The remaining two dataset sections are intentionally left
blank pending their experiments. This preserves the integrity of the current
paper narrative: the method is already theoretically grounded and empirically
substantive, but the final cross-dataset scope will be completed only after the
unfinished evidence is added.

## Appendix A. Suggested Figures and Tables for Transfer

Main table:

- [table01_redet_main_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table01_redet_main_ablation.md)
- [table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md)

Main figures:

- [fig01_redet_main_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig01_redet_main_ablation.png)
- [fig02_map_vs_epoch_main_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.png)
- [fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig03_loss_decomposition_work_dirs_redet_decoupled_kdre_probe0_reactive_student.png)
- [fig04_schedule_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig04_schedule_ablation.png)
- [fig05_ratio_gate_ablation.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig05_ratio_gate_ablation.png)
- [fig07_qualitative_grid.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig07_qualitative_grid.png)
- [fig_re_active_vs_inactive_compare.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig_re_active_vs_inactive_compare.png)

Supplementary writing aids:

- [hrsc2016_paper_full_draft.md](C:/Users/26021/Desktop/mmrotate/output_6/hrsc2016_paper_full_draft.md)
- [hrsc2016_paper_captions_and_tables.md](C:/Users/26021/Desktop/mmrotate/output_6/hrsc2016_paper_captions_and_tables.md)
- [hrsc2016_claim_evidence_audit.md](C:/Users/26021/Desktop/mmrotate/output_6/hrsc2016_claim_evidence_audit.md)
- [figure_to_text_alignment_fig01_fig02.md](C:/Users/26021/Desktop/mmrotate/output_6/figure_to_text_alignment_fig01_fig02.md)

## Acknowledgment

[Funding and project support placeholder.]
