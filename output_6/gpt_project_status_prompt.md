这是一个“实验研究仓库”，不是干净的上游 MMRotate 发布版。请按“在现有实验链路上做增量分析/增强”的思路理解它，而不是按纯上游框架思路重构它。

【仓库背景】
- 仓库基于 MMRotate 1.0.0rc1 / dev-1.x 改造。
- 当前主线任务是 HRSC2016 上的 ReDet / self-distillation / rotation-equivariant consistency（RE）研究。
- 数据协议要注意：当前 val/test 都指向 `ImageSets/test.txt`，也就是训练中 validation 和最终 test 用的是同一拆分。不要默认“修正协议”，除非显式新增配置或脚本。
- AQE 代码存在，但不是当前主线。

【主线模型与模块】
- 双视图训练：原图正常监督，旋转视图 `img_phi` 用于 RE 约束。
- 关键自定义模块包括：
  - `DualViewKeepShapeRotate`
  - `PackDualViewDetInputs`
  - `C3ProbeNeck`
  - `RotatedRetinaNetSelfDistillRE`
  - `ReDetSelfDistillRE`
  - `self_distill_losses.py`
  - `run_hrsc2016_re_sd.py`
- 研究重点不是“把上游 mmrotate 跑通”，而是继续理解/改进这套 ReDet 主线实验框架。

【目前已经完成的工作】
1. parser / summary / plotting 链路已经做过兼容性增强，能吃旧 `output_*` 与新 `work_dirs` 产物。
2. 结构化导出已经可用：单实验目录可导出 `experiment_meta.json`、`final_summary.json`、`metrics_epoch.csv/json`、`speed.json` 等。
3. ReDet 主消融的 `probe off` 五组已经全部训练完并完成结构化导出与测速：
   - `redet_plain_probe0`
   - `redet_decoupled_probe0`
   - `redet_decoupled_kd_probe0`
   - `redet_decoupled_re_probe0`
   - `redet_decoupled_kdre_probe0`
4. `plot_ready_summary.csv`、主消融表、`fig01`、`fig02` 已按最新结果重建。
5. `output_6` 已经整理了当前所有图和主表，适合作为后续汇报/继续分析的入口。

【当前最重要的实验结果】
以下是 ReDet `probe off` 主消融（单次运行，当前协议下）的结果：

- `plain`
  - best mAP = 0.9035786986
  - final mAP = 0.9009602070
  - best epoch = 15
  - fps = 4.335720138

- `decoupled`
  - best mAP = 0.9043786526
  - final mAP = 0.9009664655
  - best epoch = 55
  - fps = 5.908536020

- `kd`
  - best mAP = 0.9024677873
  - final mAP = 0.8996117115
  - best epoch = 15
  - fps = 5.924242212

- `re`
  - best mAP = 0.9038755298
  - final mAP = 0.9008802772
  - best epoch = 15
  - fps = 6.259808228

- `kd+re`
  - best mAP = 0.9021638632
  - final mAP = 0.8988212943
  - best epoch = 40
  - fps = 5.964820720

另有历史 `probe on` 结果可用于参考：
- `redet_decouple_kdre_probe1_retry_20260317_143908`
  - method_group = `kd+re`
  - probe_on = true
  - best mAP = 0.9016109109
  - final mAP = 0.8996171951
  - best epoch = 40
  - fps = 5.981186875

【当前阶段可以得出的保守结论】
- 在最新这批 ReDet `probe off` 单次实验中，`decoupled` 的 best mAP 最高（0.9044）。
- `plain`、`decoupled`、`re` 三者都在 0.9036~0.9044 左右，差距不大。
- `kd` 与 `kd+re` 在这批 `probe off` 结果中没有带来更高的单次 best mAP。
- 因为目前仍是单 seed、且采用 val=test 协议，所以这些结论只能视为当前实验观察，不应被过度解释为稳定结论。

【已经完成但要注意的汇总层修复】
- `scripts/analysis/common.py`
  - 增加了对旧目录/缺字段的容错。
  - 最近补了一个很小的空值修复：`read_text(None)` 安全返回，避免旧目录扫描时报错。
- `scripts/analysis/render_ablation_table.py`
  - 最近补了主表去噪：过滤 `debug` 试跑目录，并对同名实验去重，优先保留字段更完整的记录。
- 这些改动属于 summary / report 层，不改变训练语义。

【当前产物位置】
- 最新统一数据：
  - `output_6/plot_ready_summary.csv`
  - `output_6/plot_ready_summary.json`
- 最新主表：
  - `output_6/tables/table01_redet_main_ablation.csv`
  - `output_6/tables/table01_redet_main_ablation.md`
- 最新图：
  - `output_6/paper_report_figures/fig01_redet_main_ablation.*`
  - `output_6/paper_report_figures/fig02_map_vs_epoch_main_compare.*`
  - 以及其余 `fig03~fig07`
- 旧版汇总图也被保留在：
  - `output_6/summary_all_figures/*`

【下一步如果你要继续帮我做事，请优先按这个方向思考】
1. 不要重写训练框架，优先在现有实验仓库上做增量增强。
2. 优先围绕 ReDet 主线做分析，而不是 AQE 或大规模架构改造。
3. 接下来更值得做的是：
   - 补 `probe on` 的其余主消融组
   - 跑 gate / schedule 消融
   - 检查 `kd+re` 为什么在当前 `probe off` 单次结果中没有超过 `decoupled`
   - 对 `teacher / student / probe` 的梯度关系做更明确的验证
   - 继续完善汇报图表与定性分析
4. 任何可能改变旧结果复现链的修改，都应通过“新增配置 / 新增脚本 / 新增开关”完成，而不是直接改坏旧行为。

【如果你要直接回答我当前进度，可以这样概括】
- ReDet `probe off` 五组主消融已经全部跑完。
- 结构化结果、主表、fig01、fig02 已经重建。
- 当前单次结果里 `decoupled` 最好，`kd+re probe off` 并没有超过它。
- `probe on` 目前只有 `kd+re` 的已有结果，主矩阵还没有补齐 `probe on` 其它组。
- 当前应继续做的是更系统的消融与解释，而不是重写训练框架。
