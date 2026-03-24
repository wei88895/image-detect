# HRSC IEEE Fill Draft (Runtime-Aware)

This note aligns the current HRSC2016 results with the claims in
`hrsc_ieee_skeleton.pdf` and `ieee_math_proof_hrsc.pdf`.

## Fill Strategy

- The paper can now be filled as a stability-oriented detector paper.
- The strongest empirical claim should remain the benefit of frozen
  decoupling.
- RE should be written as a theoretically motivated auxiliary objective
  whose empirical benefit is branch- and optimization-dependent.
- Legacy probe-off `RE` / `KD+RE` rows must not be described as fair active
  RE evidence; they are now runtime-audited as inactive.
- If space is limited, keep the main table focused on plain, decoupled, KD,
  active `RE->student`, active `RE->probe`, and active `KD+RE->student`,
  and move legacy inactive rows to text or appendix.

## Revised Abstract

Oriented object detection in remote sensing requires detectors to localize
and classify arbitrarily rotated targets while remaining stable under
auxiliary supervision. This paper studies a stability-oriented framework
that combines a frozen decoupled teacher-student design, dual-view
rotation-equivariant consistency (RE), and an optional intermediate probe
branch for rotated detection on HRSC2016. The framework is motivated by a
failure mode of shared-backbone self-distillation, where auxiliary losses
can perturb the teacher representation and turn training into a
drifting-target optimization problem. We show theoretically that explicit
teacher-student decoupling removes teacher drift exactly, while KD and RE
tighten surrogate-risk bounds relative to a fixed teacher and rotated-view
risk, respectively. Empirically, the strongest and most stable result comes
from the decoupled frozen-teacher baseline, which slightly improves over the
plain ReDet baseline on HRSC2016. Runtime-aware analysis further shows that
legacy probe-off RE configurations were inactive rather than effective,
whereas repaired active RE runs reveal branch-dependent behavior: probe-side
RE remains stable, while student-side RE is optimization-sensitive and does
not consistently outperform the decoupled baseline. These results support
decoupling as the main practical gain and position RE, probe supervision,
gating, and scheduling as stability mechanisms whose effectiveness depends
on placement and optimization conditions.

## Revised Contributions

1. We formulate a unified training framework for oriented remote-sensing
   detection that integrates frozen teacher-student decoupling, dual-view
   RE, and optional probe supervision in a single ReDet-style detector.
2. We identify teacher contamination in shared-backbone self-distillation as
   a concrete source of instability and replace it with an explicitly frozen
   decoupled teacher pathway.
3. We provide a mechanism-level analysis showing how KD, RE, probe
   supervision, ratio gating, and delayed activation can be interpreted as
   stability-oriented auxiliary mechanisms rather than isolated heuristics.
4. We introduce runtime-aware experimental auditing that distinguishes
   configured RE from effective RE, thereby separating legacy inactive
   probe-off settings from repaired active student-branch and probe-branch
   RE runs.

## Table I Recommendation

### Option A: Main paper table

Use a runtime-aware main table with six rows:

| Method | Best mAP | FPS | Comment |
| --- | --- | --- | --- |
| ReDet plain | 0.9036 | 4.34 | baseline |
| ReDet + decoupled | 0.9044 | 5.91 | strongest stable baseline |
| ReDet + decoupled + KD | 0.9025 | 5.92 | near baseline, below decoupled |
| ReDet + decoupled + RE (`probe off`, `RE->student`) | 0.8146 | 6.88 | active but unstable |
| ReDet + decoupled + RE (`probe on`, `RE->probe`) | 0.9034 | 5.32 | active and stable, but below decoupled |
| ReDet + decoupled + KD + RE (`probe off`, `RE->student`) | 0.9023 | 5.25 | active, near parity, below decoupled |

Footnote:
Legacy probe-off `RE` and `KD+RE` runs are not shown as active RE evidence
 because runtime auditing identifies them as `inactive_probe_disabled`.

### Option B: Runtime-aware appendix / expanded table

If space permits, directly cite:
[table02_redet_runtime_aware_ablation.md](C:/Users/26021/Desktop/mmrotate/output_6/tables/table02_redet_runtime_aware_ablation.md)

That table explicitly separates:

- legacy inactive `RE`
- active `RE->student`
- active `RE->probe`
- legacy inactive `KD+RE`
- active `KD+RE->student`
- active `KD+RE->probe`

Use one caution when citing the expanded table: the current probe-on
`KD+RE->probe` row is labeled `branch_selected_no_diagnostics`, so it should
be treated as branch-selected but not as equally strong runtime evidence as
the repaired runs with full diagnostics.

## V-A Experimental Setup

All experiments are conducted on HRSC2016 under the current repository
protocol, where the validation and test loaders both use
`ImageSets/test.txt` for reproducibility with earlier runs. The detector
family studied in the main line is ReDet with a self-distillation training
framework that supports a frozen teacher, a trainable student, and an
optional intermediate probe branch. For rotation-equivariant consistency, we
use a dual-view pipeline in which the original image is paired with a
keep-shape rotated view of identical spatial size. Unless otherwise stated,
the main ablations follow the same 100-epoch training schedule and are
evaluated by oriented mAP on HRSC2016. Because the repository evolved from a
long-running experimental codebase, we additionally record runtime metadata
that distinguishes whether RE was merely requested in configuration or
actually entered the effective optimization path.

## V-B Main Results

Table I shows that the strongest and most stable empirical gain comes from
frozen teacher-student decoupling. The decoupled ReDet baseline achieves a
best mAP of 0.9044, slightly above the plain ReDet baseline at 0.9036, while
also maintaining comparable inference speed. Adding KD alone yields 0.9025,
which is broadly competitive but does not exceed the decoupled baseline.
These results support the main practical claim of this work: decoupling
removes a harmful source of training instability and provides the most
reliable improvement on HRSC2016.

When RE is evaluated under runtime-aware semantics, its effect depends
strongly on branch placement. The repaired probe-on `RE->probe` setting
remains stable and reaches 0.9034, which is close to the main baselines but
still below the decoupled result. By contrast, the repaired probe-off
`RE->student` setting is active yet unstable, dropping to 0.8146. The
repaired `KD+RE->student` setting partially mitigates this instability and
recovers to 0.9023, but still does not surpass the decoupled baseline.
Therefore, the current evidence supports RE as a conditional auxiliary
mechanism rather than a universally beneficial accuracy booster.

## V-C Ablation Studies

The first ablation concerns the effect of decoupling. Comparing the plain and
decoupled baselines shows that freezing and separating the teacher removes
shared-backbone contamination and gives the most reliable improvement among
the tested variants. This result is consistent with the theoretical analysis,
which proves exact elimination of teacher drift in the decoupled setting.

The second ablation concerns KD. Under a fixed teacher, KD provides an
additional supervisory signal and remains reasonably stable, but its single
run does not exceed the decoupled baseline. Accordingly, KD should be
presented as a relatively stable auxiliary constraint rather than a dominant
accuracy source in the current HRSC2016 study.

The third ablation concerns RE and requires special care. Legacy probe-off
`RE` and `KD+RE` configurations were historically interpreted as RE-enabled
runs, but runtime auditing shows that they were inactive because the RE path
still depended on a disabled probe branch. After repairing the branch
selection semantics, active RE is observed in both probe-off `RE->student`
and probe-on `RE->probe` settings. However, active RE does not lead to a
uniform gain: `RE->probe` is stable but not better than decoupling, whereas
`RE->student` is optimization-sensitive and can degrade sharply. This
runtime-aware distinction is essential for a fair interpretation of the RE
ablation.

The runtime evidence also clarifies delayed activation. In the repaired
active runs with diagnostics, the RE branch is selected from the beginning of
training, but the scheduled RE term first becomes effective at global
iteration 2801, where it enters the total loss and produces non-zero RE
gradients. Therefore, `re_path_status` alone should not be interpreted as
evidence that RE is already active in optimization; effective RE must be
judged together with schedule and in-loss indicators.

## V-D Qualitative Analysis

Qualitative comparisons can be illustrated with
[fig07_qualitative_grid.png](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures/fig07_qualitative_grid.png)
and the per-case figures in
[paper_report_figures](C:/Users/26021/Desktop/mmrotate/output_6/paper_report_figures).
The qualitative section should be framed conservatively: it can be used to
show representative oriented detections and error modes, but not to argue
that RE consistently improves all cases. A safe description is that the
decoupled ReDet line produces strong oriented detections on HRSC2016, while
the qualitative cases motivate why geometric consistency remains an
interesting but optimization-sensitive auxiliary objective.

## V-E Discussion

The discussion should explicitly separate mechanism validity from empirical
gain. First, the current results support the central stability argument of
the paper: shared-backbone self-distillation risks contaminating the teacher,
whereas frozen decoupling provides the cleanest and most reliable empirical
improvement. Second, KD is compatible with this fixed-teacher view but, in
the current HRSC2016 evidence, should be described as supportive rather than
decisive. Third, RE remains theoretically well motivated and now has
runtime-audited active implementations, yet its empirical effect depends on
where the constraint is attached. Probe-side RE is comparatively stable,
whereas student-side RE is much more optimization-sensitive and currently
fails to deliver a robust gain over decoupling. Accordingly, probe, gate, and
schedule should be written as stability mechanisms that shape auxiliary
optimization, not as modules already proven to provide monotonic accuracy
improvements.

This interpretation is also consistent with the mathematical note. The
theory certifies exact removal of teacher drift and conditional surrogate-risk
improvements, but it does not claim a universal mAP gain. The current
experiments therefore complete the theory-experiment loop in a defensible
way: they strongly support the decoupling claim, clarify the active versus
inactive RE semantics, and show that the remaining RE question is not
whether the branch exists, but whether a given branch placement yields stable
optimization.

## Safe Claims

- Frozen teacher-student decoupling is the strongest and most stable
  empirical result on HRSC2016.
- KD is reasonably stable under a fixed teacher, but it is not yet the main
  performance driver.
- Active RE must be distinguished from configured-but-inactive RE.
- `RE->probe` is currently more stable than `RE->student`.
- The current value of RE lies more in mechanism validation and branchwise
  diagnosis than in a proven universal accuracy gain.

## Unsafe Claims

- RE has been stably proven to improve HRSC2016.
- Probe-off RE ablations already proved that RE has no benefit.
- `KD+RE` has been fairly validated and shown to be inferior to decoupling in
  general.
- Gate or schedule has already been fully proven to improve accuracy, as
  opposed to helping optimization in some settings.
- The current speed plots represent pure model-only microbenchmark speed.
