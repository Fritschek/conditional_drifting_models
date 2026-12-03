# OFDM architecture/reuse screen

One generator seed; SD across receiver initializations, not generator-seed uncertainty.

Fixed final EMA, 10 dB physical test. No checkpoint selection.

| Receiver training source | Mean BER | Receiver-seed SD | Energy mean | Energy variance | p90/p99 counts |
|---|---:|---:|---:|---:|---:|
| analytic | 0.062017 | 0.000403 | 1.0993 | 0.7033 | 1590/163 |
| generic128_fresh | 0.095775 | 0.000376 | 0.8362 | 0.1517 | 0/0 |
| generic256_fresh | 0.106643 | 0.000799 | 0.8593 | 0.1381 | 2/0 |
| multiplicative256_fresh | 0.066224 | 0.000532 | 0.9597 | 0.6369 | 1215/117 |
| generic256_bank1024 | 0.105407 | 0.000484 | 0.8095 | 0.1418 | 1/0 |
| multiplicative256_bank1024 | 0.066308 | 0.000056 | 0.9543 | 0.6267 | 1208/106 |
| structural_gaussian | 0.062185 | 0.000307 | 1.0972 | 0.7011 | 1578/139 |

## Paired architecture/reuse contrasts

Negative differences mean lower BER for the first named arm.

- generic256_fresh minus generic128_fresh: +0.010868 mean paired BER difference.
- multiplicative256_fresh minus generic256_fresh: -0.040419 mean paired BER difference.
- generic256_bank1024 minus generic256_fresh: -0.001236 mean paired BER difference.
- multiplicative256_bank1024 minus multiplicative256_fresh: +0.000084 mean paired BER difference.

Anchor reuse restricts diversity at a fixed observation budget. It does not
test diversity above the fresh-input recipe or training from fixed observations.
The multiplicative architecture supplies physical structure. Its comparison to
the generic MLP is an inductive-bias intervention, not a new loss comparison.
