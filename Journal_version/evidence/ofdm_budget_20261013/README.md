# Bounded OFDM continuation evidence

Read [the results](../../ofdm_followup_results_20261013.md) and the
[frozen continuation protocol](../../ofdm_budget_continuation_protocol_20261013.md).

Each condition has the original 10k endpoint plus explicit 20k/40k continuations
for Sinkhorn and Flow, three paired receiver seeds per endpoint and three
physical references. There are 105 physical test curve points per condition,
plus 21 nominal-point validation rows. Training/validation/test streams are
separate. Validation selection can return null; every test endpoint is retained.

Folders contain source/parent/runtime manifests, full compact results, reports,
execution-host audits and checksums. The results include generator learning
traces, actual cumulative costs, input/output counts, energy quantiles and
pairwise block-error-difference sums/squared sums. Model/optimizer weights stay
in ignored local results. No new independent generator replicas are claimed.

The plot source is `Journal_version/figures_src/plot_ofdm_followup_20261013.py`.
Its BER error bars are receiver-seed standard deviations; they are not
generator-seed uncertainty or independent-bit confidence intervals. Tail plots
use actual exceedance counts without clipping zero counts to positive values.

Reproduce local audits with:

```bash
python scripts/report_ofdm_followup.py --suite-dir results/ofdm_budget_clean_20261013
python scripts/report_ofdm_followup.py --suite-dir results/ofdm_budget_interference_20261013
```
