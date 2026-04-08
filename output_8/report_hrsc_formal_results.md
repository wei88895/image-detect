# HRSC Formal Result Summary

## Final comparison
- Frozen decoupled baseline best mAP: 0.9046 @ epoch 35
- Anchor-release baseline best mAP: 0.9047 @ epoch 35
- Anchor-release + KD best mAP: 0.9019 @ epoch 20
- Frozen decoupled + KD + RE (student) best mAP: 0.9013 @ epoch 85
- Frozen decoupled + KD + RE + coupling best mAP: 0.9004 @ epoch 10

## Stage conclusions
- Anchor-release baseline is essentially tied with the frozen decoupled baseline.
- Anchor-release + KD remains below both baselines.
- Frozen decoupled + KD + RE (student) also remains below the frozen decoupled baseline.
- Adding coupling does not improve the best score and causes a much worse late-stage collapse in this run.
- The strongest validated claim remains the frozen decoupled baseline itself.

## Practical reading
- Best result among these five runs: anchor_release_baseline with 0.9047
- Coupling run final mAP dropped to 0.8088, so the current coupling implementation should be treated as unstable.
