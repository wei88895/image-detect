# DOTA v3_safe 5->15 Epoch Report

- Experiment: `redet_dota_chain_step07_anchor_release_kdre_probe_coupling_formal5_v3_safe`
- Chain: `anchor-release + KD + RE + probe + coupling`
- Input size: `800x800`
- Best mAP: `0.6764` at epoch `5`
- Final mAP: `0.4998` at epoch `15`
- Drop (best-final): `0.1765`
- Best checkpoint: `C:\Users\26021\Desktop\mmrotate\work_dirs\redet_dota_chain_step07_anchor_release_kdre_probe_coupling_formal5_v3_safe\best_dota_mAP_epoch_5.pth`
- Final checkpoint: `C:\Users\26021\Desktop\mmrotate\work_dirs\redet_dota_chain_step07_anchor_release_kdre_probe_coupling_formal5_v3_safe\epoch_15.pth`

Key interpretation:
- The resumed run has been merged with the original 5-epoch run, so epoch-wise metrics now correctly cover epochs 1 through 15.
- The true global best remains epoch 5, which now matches the persisted best checkpoint.
- After epoch 5, the full chain remains trainable but shows unstable validation behavior on DOTA under the current safe setting.
