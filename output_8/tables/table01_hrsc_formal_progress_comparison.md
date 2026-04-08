| Label | Exp | Teacher Stability | KD | RE | Coupling | RE Branch | Best mAP | Best Epoch | Final mAP | Final Epoch |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| frozen_decoupled_baseline | redet_decoupled_probe0_formal_anchorcmp_v1 | False | False | False | False | probe | 0.9046 | 35 | 0.9017 | 100 |
| anchor_release_baseline | redet_anchor_release_probe0_formal_v1 | True | False | False | False | probe | 0.9047 | 35 | 0.9025 | 100 |
| anchor_release_kd | redet_anchor_release_kd_probe0_formal_v1 | True | True | False | False | probe | 0.9019 | 20 | 0.8991 | 100 |
| frozen_decoupled_kdre_student | redet_hrsc_decoupled_kdre_probe0_reactive_student_formal_v1 | False | True | True | False | student | 0.9013 | 85 | 0.8915 | 100 |
| frozen_decoupled_kdre_coupling_student | redet_hrsc_decoupled_kdre_coupling_probe0_reactive_student_formal_v1 | False | True | True | True | student | 0.9004 | 10 | 0.8088 | 100 |