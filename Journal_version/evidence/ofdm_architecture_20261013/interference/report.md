# OFDM architecture/reuse screen

One generator seed; SD across receiver initializations, not generator-seed uncertainty.

Fixed final EMA, 10 dB physical test. No checkpoint selection.

| Receiver training source | Mean BER | Receiver-seed SD | Energy mean | Energy variance | p90/p99 counts |
|---|---:|---:|---:|---:|---:|
| analytic | 0.083962 | 0.000269 | 1.2004 | 0.8036 | 1655/155 |
| generic128_fresh | 0.116717 | 0.000599 | 0.8699 | 0.1586 | 0/0 |
| generic256_fresh | 0.125854 | 0.000655 | 0.8919 | 0.1430 | 0/0 |
| multiplicative256_fresh | 0.087234 | 0.000216 | 0.9897 | 0.6394 | 1051/84 |
| generic256_bank1024 | 0.125136 | 0.000464 | 0.8383 | 0.1462 | 0/0 |
| multiplicative256_bank1024 | 0.087120 | 0.000449 | 0.9814 | 0.6203 | 999/92 |
| structural_gaussian | 0.085020 | 0.000528 | 1.1997 | 0.7078 | 1471/133 |
| structural_mixture | 0.083949 | 0.000192 | 1.2069 | 0.7979 | 1611/163 |

## Paired architecture/reuse contrasts

Negative differences mean lower BER for the first named arm.

- generic256_fresh minus generic128_fresh: +0.009137 mean paired BER difference.
- multiplicative256_fresh minus generic256_fresh: -0.038621 mean paired BER difference.
- generic256_bank1024 minus generic256_fresh: -0.000718 mean paired BER difference.
- multiplicative256_bank1024 minus multiplicative256_fresh: -0.000114 mean paired BER difference.

Anchor reuse restricts diversity at a fixed observation budget. It does not
test diversity above the fresh-input recipe or training from fixed observations.
The multiplicative architecture supplies physical structure. Its comparison to
the generic MLP is an inductive-bias intervention, not a new loss comparison.
