# DOTA v3_safe 5-Epoch Result

- Experiment: `redet_dota_chain_step07_anchor_release_kdre_probe_coupling_formal5_v3_safe`
- Dataset: `DOTADataset`
- Input size: `800x800`
- Chain: `anchor-release + KD + RE + probe + coupling`
- Best mAP: `0.6764` @ epoch `5`
- Final mAP: `0.6764` @ epoch `5`
- Drop: `0.0`

## Notes

- This run completed successfully under the safer DOTA setting.
- The previous `v2` failure was confirmed as CUDA OOM; `v3_safe` resolved it by shrinking the input and coupling load.
- The run can be resumed from `epoch_5.pth` by increasing `max_epochs` and enabling resume mode.