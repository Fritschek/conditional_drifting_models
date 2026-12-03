# OFDM follow-up

One fitted-model seed/trajectory; receiver-seed SD is not generator-seed uncertainty.

| Training source | Mean physical BER at 10 dB | Receiver-seed SD |
|---|---:|---:|
| analytic | 0.0842892 | 0.0002703 |
| flow_update10000 | 0.1225141 | 0.0015227 |
| flow_update20000 | 0.1217379 | 0.0010595 |
| flow_update40000 | 0.1227560 | 0.0005787 |
| sinkhorn_update10000 | 0.1274612 | 0.0014994 |
| sinkhorn_update20000 | 0.1276877 | 0.0008561 |
| sinkhorn_update40000 | 0.1324432 | 0.0008511 |

| Source | Mean energy | Energy variance | Above physical 90th threshold | Above physical 99th threshold |
|---|---:|---:|---:|---:|
| analytic | 1.19708 | 0.81281 | 1594/16384 | 187/16384 |
| analytic (physical floor) | 1.20219 | 0.80498 | 1649/16384 | 180/16384 |
| sinkhorn_update10000 | 0.87297 | 0.15415 | 0/16384 | 0/16384 |
| sinkhorn_update10000 (physical floor) | 1.20219 | 0.80498 | 1649/16384 | 180/16384 |
| sinkhorn_update20000 | 1.00574 | 0.49906 | 657/16384 | 0/16384 |
| sinkhorn_update20000 (physical floor) | 1.20219 | 0.80498 | 1649/16384 | 180/16384 |
| sinkhorn_update40000 | 1.01874 | 0.68853 | 1315/16384 | 4/16384 |
| sinkhorn_update40000 (physical floor) | 1.20219 | 0.80498 | 1649/16384 | 180/16384 |
| flow_update10000 | 0.67266 | 0.06092 | 5/16384 | 0/16384 |
| flow_update10000 (physical floor) | 1.20219 | 0.80498 | 1649/16384 | 180/16384 |
| flow_update20000 | 0.82159 | 0.10883 | 11/16384 | 0/16384 |
| flow_update20000 (physical floor) | 1.20219 | 0.80498 | 1649/16384 | 180/16384 |
| flow_update40000 | 0.84667 | 0.13057 | 30/16384 | 0/16384 |
| flow_update40000 (physical floor) | 1.20219 | 0.80498 | 1649/16384 | 180/16384 |

Validation selection: `{"sinkhorn": null, "flow": null}`. All test endpoints are retained.
