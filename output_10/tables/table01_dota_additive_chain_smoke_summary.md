# DOTA Additive Chain Smoke Summary

| step | experiment_name | chain_stage | teacher_state | kd | re | probe | coupling | re_runtime_state | best_mAP | final_mAP | coupling_loss | probe_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | redet_dota_chain_step01_plain_smoke | plain | not_requested | False | False | False | False | not_requested | 0.7540004849433899 | 0.7540004849433899 | None |  |
| 2 | redet_dota_chain_step02_decoupled_smoke | decoupled | not_requested | False | False | False | False | not_requested | 0.0 | 0.0 | None |  |
| 3 | redet_dota_chain_step03_anchor_release_smoke | anchor_release | bootstrap_only | False | False | False | False | not_requested | 0.0 | 0.0 | None |  |
| 4 | redet_dota_chain_step04_anchor_release_kd_smoke | anchor_release_kd | bootstrap_only | True | False | False | False | not_requested | 0.0 | 0.0 | None |  |
| 5 | redet_dota_chain_step05_anchor_release_kdre_smoke | anchor_release_kdre | anchor_release_active | True | True | False | False | effective_in_total_loss | 0.0 | 0.0 | 0.0 |  |
| 6 | redet_dota_chain_step06_anchor_release_kdre_probe_smoke | anchor_release_kdre_probe | bootstrap_only | True | True | True | False | effective_in_total_loss | 0.0 | 0.0 | 0.0 | 2.708641474776798 |
| 7 | redet_dota_chain_step07_anchor_release_kdre_probe_coupling_smoke | anchor_release_kdre_probe_coupling | bootstrap_only | True | True | True | True | effective_in_total_loss | 0.0 | 0.0 | 0.9624389347658455 | 2.6627575874328615 |