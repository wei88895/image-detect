# ReDet Probe-Off Speed Fairness Audit

## Scope

Audited experiments:

- `redet_plain_probe0`
- `redet_decoupled_probe0`
- `redet_decoupled_kd_probe0`
- `redet_decoupled_re_probe0`
- `redet_decoupled_kdre_probe0`

Audited artifacts:

- `work_dirs/<exp>/speed.json`
- `work_dirs/<exp>/final_summary.json`
- copied config under each `work_dirs/<exp>/*.py`
- benchmark implementation in `tools/analysis_tools/export_redet_experiment.py`
- inference branch logic in `mmrotate/models/detectors/redet_self_distill_re.py`

## Audit Result

### Conditions that are effectively consistent

The following items are consistent across all five runs:

- benchmark script: all speeds are produced by `tools/analysis_tools/export_redet_experiment.py`
- checkpoint selection policy: all five `last_checkpoint` files point to `epoch_100.pth`
- benchmark sample count / warmup:
  - `num_samples = 180`
  - `warmup = 20`
- test dataloader batch size:
  - `batch_size = 1`
- test split:
  - all use `ImageSets/test.txt`
- test pipeline structure:
  - `LoadImageFromFile`
  - `Resize`
  - `LoadAnnotations`
  - `ConvertBoxType`
  - `PackDetInputs`
- env setting:
  - `cudnn_benchmark = False`
- fp16 / amp:
  - no experiment defines fp16 inference or AMP-specific benchmark logic

### Conditions that are not strictly identical

These items are not literally identical and should be treated as fairness caveats:

1. **Inference object is not the same class**
   - `redet_plain_probe0` benchmarks a raw `mmdet.CascadeRCNN`
   - the other four benchmark `ReDetSelfDistillRE`
   - the wrapped variants then route inference to the student branch

2. **Inference branch metadata differs**
   - decoupled / kd / re / kd+re explicitly use `inference_branch='student'`
   - plain has no `teacher/student/probe` branch concept at all

3. **Benchmark measures more than model forward**
   - in `export_redet_experiment.py`, the timer wraps `run_single_sample(...)`
   - `run_single_sample(...)` calls `dataset[index]` inside the timed region
   - therefore the reported latency includes:
     - sample fetch
     - image decode / file IO
     - test pipeline transforms
     - annotation loading
     - collation
     - model `test_step`
   - this is **not pure inference latency**

4. **All runs include annotation loading in the timed path**
   - the benchmark dataset is built from `cfg.test_dataloader.dataset`
   - current test dataset pipeline includes `LoadAnnotations`
   - this adds non-inference overhead and increases noise

5. **Visualization hooks exist in config but are not the main timing issue**
   - configs still define `DetVisualizationHook`
   - however the benchmark path does not call `runner.test()`
   - it directly calls `model.test_step(...)`
   - so the hook definition is not the main reason for the measured gap

## Why plain is most likely slower

The most likely reason is **benchmark methodology noise**, not that plain ReDet is intrinsically slower.

Evidence:

- `plain` latency is measured by the same helper, but that helper times `dataset[index]` plus model inference together.
- all five runs have very large latency variance:
  - std is about `83~90 ms`
  - that is too large for a clean pure-model GPU timing result
- because file IO and preprocessing are included, results are sensitive to:
  - OS file cache state
  - CPU load
  - background process interference
  - when the benchmark was run

So the current `plain = 4.34 FPS` versus others around `5.9~6.3 FPS` should **not** be treated as trustworthy model-only speed evidence.

## Bottom Line

- The five runs are **partially comparable**, but **not fully fair as a pure speed comparison**.
- The main unfairness is **benchmark design**, not parser/report bookkeeping.
- I did **not** find a summary-layer bug that explains the `plain` slowdown.
- I did find that the current speed numbers are better interpreted as:
  - end-to-end single-sample latency under the current test dataset pipeline
  - **not** clean model inference FPS

## Recommendation

Yes, speed should be re-measured before using it in a serious comparison slide or paper table.

For a quick re-check with the current benchmark harness, run the five experiments back-to-back in one shell, preferably twice and trust the second pass more than the first:

```powershell
$py = 'C:\Users\26021\miniconda3\envs\quant\python.exe'
$exps = @(
  'redet_plain_probe0',
  'redet_decoupled_probe0',
  'redet_decoupled_kd_probe0',
  'redet_decoupled_re_probe0',
  'redet_decoupled_kdre_probe0'
)
for ($round = 1; $round -le 2; $round++) {
  foreach ($e in $exps) {
    & $py tools\analysis_tools\export_redet_experiment.py `
      --work-dir ("work_dirs\" + $e) `
      --benchmark `
      --speed-count 200 `
      --warmup 20
  }
}
```

If you want a **strictly fair model-only speed result**, the benchmark script should later be revised so the timer excludes `dataset[index]` and only times the forward/test-step path. That would be a benchmark-tool change, not a training change.
