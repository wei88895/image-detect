# Innovation 1 Formal Comparison

This folder isolates the formal HRSC2016 comparison for the first innovation (teacher stabilization).

Runs included:
- Frozen decoupled baseline
- Anchor-release baseline
- Anchor-release + KD

Stage conclusion:
- The anchor-release baseline does not degrade the established baseline, but it also does not deliver a stronger empirical gain.
- The anchor-release + KD setting is weaker than both baselines under the current implementation.
- Therefore, the first innovation is currently better interpreted as a teacher-stabilization extension rather than a stronger replacement for the frozen decoupled baseline.

Files:
- tables/table01_innovation1_formal_comparison.*
- figures/fig01_innovation1_formal_bar_best_final.png
- figures/fig02_innovation1_formal_map_vs_epoch.png
- artifacts/<experiment_name>/