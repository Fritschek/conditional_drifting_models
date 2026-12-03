# Same-generator WGAN-GP comparison

One generator seed per schedule; uncertainty below is receiver-seed SD.
Validation-selected endpoint: **critic5_raw**. Adequacy gate: False.

| Receiver training source | Physical BER, 10 dB | Receiver-seed SD | Validation BER |
|---|---:|---:|---:|
| analytic | 0.085176 | 0.000387 | 0.086061 |
| critic1_raw | 0.473669 | 0.001142 | 0.473243 |
| critic1_ema | 0.487560 | 0.000528 | 0.489154 |
| critic5_raw | 0.216706 | 0.001370 | 0.217908 |
| critic5_ema | 0.418384 | 0.005930 | 0.417828 |
| sinkhorn | 0.088880 | 0.000992 | 0.089936 |
| structural_gaussian | 0.086300 | 0.000772 | 0.087313 |
| structural_mixture | 0.084733 | 0.000093 | 0.085754 |

## Training accounting

- critic1: 2560000 observations; 10000 critic and 10000 generator updates; 51.69 measured update seconds.
- critic5: 2560000 observations; 10000 critic and 2000 generator updates; 34.71 measured update seconds.

All endpoints are retained. Observation exposure is matched; optimizer counts
and total compute are not. This is a bounded adequacy screen, not a final
generator-seed comparison or evidence against all WGAN configurations.
