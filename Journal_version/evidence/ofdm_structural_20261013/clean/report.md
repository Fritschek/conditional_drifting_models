# OFDM follow-up

One fitted-model seed/trajectory; receiver-seed SD is not generator-seed uncertainty.

| Training source | Mean physical BER at 10 dB | Receiver-seed SD |
|---|---:|---:|
| analytic | 0.0637140 | 0.0003516 |
| structural_gaussian | 0.0634039 | 0.0001726 |

| Source | Mean energy | Energy variance | Above physical 90th threshold | Above physical 99th threshold |
|---|---:|---:|---:|---:|
| analytic | 1.09285 | 0.69912 | 1584/16384 | 145/16384 |
| analytic (physical floor) | 1.10575 | 0.71351 | 1600/16384 | 147/16384 |
| structural_gaussian | 1.10107 | 0.72253 | 1616/16384 | 146/16384 |
| structural_gaussian (physical floor) | 1.10575 | 0.71351 | 1600/16384 | 147/16384 |
| parent_sinkhorn_1 | 0.83489 | 0.15008 | 2/16384 | 0/16384 |
| parent_sinkhorn_1 (physical floor) | 1.10575 | 0.71351 | 1600/16384 | 147/16384 |
| parent_flow_32 | 0.63858 | 0.06628 | 6/16384 | 0/16384 |
| parent_flow_32 (physical floor) | 1.10575 | 0.71351 | 1600/16384 | 147/16384 |
