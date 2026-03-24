## RE-Active Wording for Paper Draft

### Main paragraph

To avoid conflating configured RE with effective RE, we explicitly distinguish
the configured target branch (`re_target_branch`) from the runtime-effective
state. In the legacy probe-off setting
(`redet_decoupled_re_probe0` / `redet_decoupled_kdre_probe0`), RE was
requested in configuration but remained inactive at runtime
(`re_active=false`, `re_inactive_reason='probe_disabled'`), so these runs
should not be interpreted as fair evidence against RE. In the repaired
student-branch setting
(`redet_decoupled_re_probe0_reactive_student` and
`redet_decoupled_kdre_probe0_reactive_student`), the RE branch is selected
from the beginning of training, while the scheduled RE term becomes effective
only after the delayed-start point, first observed at global iteration 2801,
where it enters the total loss and produces non-zero RE gradients. This shows
that the repaired student-branch runs evaluate active RE rather than the
earlier silent probe-disabled configuration. However, activation alone does
not guarantee a gain: on HRSC2016, active RE attached to the probe branch
remains stable (`redet_decoupled_re_probe1_reactive_probe`, best mAP
0.9034), whereas the probe-off student-branch variant is optimization-sensitive
(`redet_decoupled_re_probe0_reactive_student`, best mAP 0.8146), and the
KD+RE student-branch variant is only near-parity with the decoupled baseline
(`redet_decoupled_kdre_probe0_reactive_student`: 0.9023 vs.
`redet_decoupled_probe0`: 0.9044). Therefore, the current evidence supports
RE as a theoretically motivated but branch- and optimization-dependent
auxiliary objective, while the strongest empirical claim remains the stability
benefit of decoupled frozen-teacher training.

### Shorter variant

We distinguish configured RE from runtime-effective RE. The legacy probe-off
RE runs were requested but inactive because the RE path still depended on the
probe branch, whereas the repaired student-branch runs show active RE only
after the delayed-start point, where the RE term enters the total loss and
produces non-zero gradients. This repair resolves the earlier semantic
ambiguity, but active RE does not yet yield a consistent gain on HRSC2016:
probe-branch RE is stable, whereas student-branch RE remains optimization-
sensitive and does not outperform the decoupled baseline.

### Evidence anchors from current `output_6`

- `redet_decoupled_re_probe0`: `re_runtime_state=inactive_probe_disabled`
- `redet_decoupled_kdre_probe0`: `re_runtime_state=inactive_probe_disabled`
- `redet_decoupled_re_probe0_reactive_student`:
  `re_runtime_state=effective_in_total_loss`,
  `re_runtime_first_schedule_active_iter=2801`,
  `re_runtime_first_in_total_loss_iter=2801`
- `redet_decoupled_kdre_probe0_reactive_student`:
  `re_runtime_state=effective_in_total_loss`,
  `re_runtime_first_schedule_active_iter=2801`,
  `re_runtime_first_in_total_loss_iter=2801`
- `redet_decoupled_re_probe1_reactive_probe`:
  `re_runtime_state=effective_in_total_loss`
