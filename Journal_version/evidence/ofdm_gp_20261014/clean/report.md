# Same-generator WGAN-GP comparison

One generator seed per schedule; uncertainty below is receiver-seed SD.
Validation-selected endpoint: **critic5_raw**. Adequacy gate: False.

| Receiver training source | Physical BER, 10 dB | Receiver-seed SD | Validation BER |
|---|---:|---:|---:|
| analytic | 0.064341 | 0.000476 | 0.064204 |
| critic1_raw | 0.484132 | 0.001094 | 0.483067 |
| critic1_ema | 0.496159 | 0.000802 | 0.494728 |
| critic5_raw | 0.169196 | 0.002426 | 0.170048 |
| critic5_ema | 0.414421 | 0.005411 | 0.412929 |
| sinkhorn | 0.068106 | 0.000661 | 0.068068 |
| structural_gaussian | 0.064085 | 0.000226 | 0.064022 |

## Training accounting

- critic1: 2560000 observations; 10000 critic and 10000 generator updates; 51.57 measured update seconds.
- critic5: 2560000 observations; 10000 critic and 2000 generator updates; 34.41 measured update seconds.

All endpoints are retained. Observation exposure is matched; optimizer counts
and total compute are not. This is a bounded adequacy screen, not a final
generator-seed comparison or evidence against all WGAN configurations.
