# OFDM follow-up

One fitted-model seed/trajectory; receiver-seed SD is not generator-seed uncertainty.

| Training source | Mean physical BER at 10 dB | Receiver-seed SD |
|---|---:|---:|
| analytic | 0.0850198 | 0.0002695 |
| structural_gaussian | 0.0859413 | 0.0002684 |
| structural_mixture | 0.0850256 | 0.0005916 |

| Source | Mean energy | Energy variance | Above physical 90th threshold | Above physical 99th threshold |
|---|---:|---:|---:|---:|
| analytic | 1.19396 | 0.78890 | 1594/16384 | 153/16384 |
| analytic (physical floor) | 1.20339 | 0.80535 | 1627/16384 | 147/16384 |
| structural_gaussian | 1.20361 | 0.72827 | 1509/16384 | 137/16384 |
| structural_gaussian (physical floor) | 1.20339 | 0.80535 | 1627/16384 | 147/16384 |
| structural_mixture | 1.21193 | 0.83299 | 1681/16384 | 154/16384 |
| structural_mixture (physical floor) | 1.20339 | 0.80535 | 1627/16384 | 147/16384 |
| parent_sinkhorn_1 | 0.86869 | 0.15593 | 0/16384 | 0/16384 |
| parent_sinkhorn_1 (physical floor) | 1.20339 | 0.80535 | 1627/16384 | 147/16384 |
| parent_flow_32 | 0.67111 | 0.05884 | 5/16384 | 0/16384 |
| parent_flow_32 (physical floor) | 1.20339 | 0.80535 | 1627/16384 | 147/16384 |
