# OFDM follow-up

One fitted-model seed/trajectory; receiver-seed SD is not generator-seed uncertainty.

| Training source | Mean physical BER at 10 dB | Receiver-seed SD |
|---|---:|---:|
| analytic | 0.0631935 | 0.0006701 |
| flow_update10000 | 0.1034539 | 0.0010889 |
| flow_update20000 | 0.1041946 | 0.0014598 |
| flow_update40000 | 0.1041627 | 0.0009450 |
| sinkhorn_update10000 | 0.1078753 | 0.0014572 |
| sinkhorn_update20000 | 0.1057786 | 0.0012970 |
| sinkhorn_update40000 | 0.1031225 | 0.0009483 |

| Source | Mean energy | Energy variance | Above physical 90th threshold | Above physical 99th threshold |
|---|---:|---:|---:|---:|
| analytic | 1.09778 | 0.71443 | 1622/16384 | 178/16384 |
| analytic (physical floor) | 1.10082 | 0.70895 | 1624/16384 | 165/16384 |
| sinkhorn_update10000 | 0.83968 | 0.14823 | 0/16384 | 0/16384 |
| sinkhorn_update10000 (physical floor) | 1.10082 | 0.70895 | 1624/16384 | 165/16384 |
| sinkhorn_update20000 | 0.94999 | 0.47306 | 825/16384 | 0/16384 |
| sinkhorn_update20000 (physical floor) | 1.10082 | 0.70895 | 1624/16384 | 165/16384 |
| sinkhorn_update40000 | 0.95970 | 0.62626 | 1428/16384 | 3/16384 |
| sinkhorn_update40000 (physical floor) | 1.10082 | 0.70895 | 1624/16384 | 165/16384 |
| flow_update10000 | 0.63913 | 0.06796 | 6/16384 | 0/16384 |
| flow_update10000 (physical floor) | 1.10082 | 0.70895 | 1624/16384 | 165/16384 |
| flow_update20000 | 0.77140 | 0.11858 | 33/16384 | 0/16384 |
| flow_update20000 (physical floor) | 1.10082 | 0.70895 | 1624/16384 | 165/16384 |
| flow_update40000 | 0.77739 | 0.13613 | 39/16384 | 0/16384 |
| flow_update40000 (physical floor) | 1.10082 | 0.70895 | 1624/16384 | 165/16384 |

Validation selection: `{"sinkhorn": null, "flow": null}`. All test endpoints are retained.
