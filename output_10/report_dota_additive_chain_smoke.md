# DOTA Additive Chain Smoke Report

All seven additive-chain smoke runs completed successfully.

Key checks:
- Step 5 (`+ RE`) reached `effective_in_total_loss` on the student RE branch.
- Step 6 (`+ probe`) kept RE active while adding probe supervision.
- Step 7 (`+ coupling`) kept KD/RE/probe active and also produced non-zero coupling losses in training.
- The sequence was run with `batch_size=1` for stability; step 7 used roughly 7.1-7.3 GB GPU memory during training, so larger batch sizes should be re-profiled before formal DOTA runs.
