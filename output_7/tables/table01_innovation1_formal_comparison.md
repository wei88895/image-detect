# Table 01. Formal comparison for Innovation 1 (teacher stabilization)

| Setting | Teacher mode | KD | Best epoch | Best mAP | Final mAP | Delta best vs decoupled | Runtime state | Momentum used | Release gate mean |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Frozen decoupled baseline | frozen_decoupled | no | 35 | 0.9046 | 0.9017 | +0.0000 | not_requested | no |  |
| Anchor-release baseline | anchor_release | no | 35 | 0.9047 | 0.9025 | +0.0001 | anchor_release_no_momentum_route | no | 0.0518 |
| Anchor-release + KD | anchor_release | yes | 20 | 0.9019 | 0.8991 | -0.0026 | anchor_release_active | yes | 0.1156 |

Key reading:
- The anchor-release baseline is essentially tied with the frozen decoupled baseline on best mAP.
- Anchor-release + KD remains below the two baselines and does not show late-stage recovery by epoch 100.
- The teacher stabilization mechanism is runtime-active, but its current benefit is not stronger than the established frozen decoupled baseline.