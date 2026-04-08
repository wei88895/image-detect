# HRSC Field Summary Notes

This package reorganizes the current HRSC results using the requested fields:
- step
- method_name
- teacher_state
- re_branch
- kd / re / probe / coupling
- best_map / best_epoch / final_mAP
- input_size / params_m / gflops / fps
- schedule_mode / gate_mode

Source split:
- Steps 1-6 come from `output_6/plot_ready_summary.csv` (original runtime-aware main line).
- Steps 7-11 come from `output_8/tables/table01_hrsc_formal_progress_comparison.csv` (later formal continuation runs).

Interpretation highlights:
- The strongest validated line remains the frozen decoupled baseline family.
- Anchor-release keeps the baseline roughly intact but does not yield a stronger headline result.
- KD, RE, and especially coupling currently do not provide a stable gain over the frozen decoupled baseline on HRSC2016.
