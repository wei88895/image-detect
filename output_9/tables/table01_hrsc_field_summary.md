# HRSC Field Summary

| step | method_name | teacher_state | re_branch | kd | re | probe | coupling | best_map | best_epoch | final_mAP | input_size | params_m | gflops | fps | schedule_mode | gate_mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ReDet plain | shared/plain | none | no | no | off | no | 0.9036 | 15 | 0.9010 | 800x512 | NA | NA | 4.34 | standard | off |
| 2 | ReDet + decoupled | frozen decoupled | none | no | no | off | no | 0.9044 | 55 | 0.9010 | 800x512 | NA | NA | 5.91 | standard | off |
| 3 | ReDet + decoupled + KD | frozen decoupled | none | yes | no | off | no | 0.9025 | 15 | 0.8996 | 800x512 | NA | NA | 5.92 | standard | gaussian |
| 4 | ReDet + decoupled + RE | frozen decoupled | student | no | yes | off | no | 0.8146 | 55 | 0.5407 | 800x512 | NA | NA | 6.88 | standard | gaussian |
| 5 | ReDet + decoupled + RE | frozen decoupled | probe | no | yes | on | no | 0.9034 | 30 | 0.9025 | 800x512 | NA | NA | 5.32 | standard | gaussian |
| 6 | ReDet + decoupled + KD + RE | frozen decoupled | student | yes | yes | off | no | 0.9023 | 20 | 0.7230 | 800x512 | NA | NA | 5.25 | standard | gaussian |
| 7 | Frozen decoupled baseline (formal) | frozen decoupled | none | no | no | off | no | 0.9046 | 35 | 0.9017 | 800x512 | NA | NA | NA | standard | off |
| 8 | Anchor-release baseline | anchor-release (no momentum route) | none | no | no | off | no | 0.9047 | 35 | 0.9025 | 800x512 | NA | NA | NA | standard | release |
| 9 | Anchor-release + KD | anchor-release active | none | yes | no | off | no | 0.9019 | 20 | 0.8991 | 800x512 | NA | NA | NA | standard | release + gaussian |
| 10 | Frozen decoupled + KD + RE (formal) | frozen decoupled | student | yes | yes | off | no | 0.9013 | 85 | 0.8915 | 800x512 | NA | NA | NA | standard | gaussian |
| 11 | Frozen decoupled + KD + RE + coupling | frozen decoupled | student | yes | yes | off | yes | 0.9004 | 10 | 0.8088 | 800x512 | NA | NA | NA | standard | gaussian |

Notes:
- `fps` is carried over only for the original runtime-aware main line; later formal continuation runs were not re-benchmarked and are marked as `NA`.
- `params_m` and `gflops` are currently marked as `NA` because these runs were not re-profiled under a unified inference-complexity protocol.
- `input_size` follows the common HRSC resize setting `800x512` used by the current ablation wrapper.