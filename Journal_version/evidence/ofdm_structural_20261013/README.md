# Observed-pair OFDM structural controls

See [results](../../ofdm_followup_results_20261013.md) and the
[frozen protocol](../../ofdm_structural_protocol_20261013.md).

`clean/` and `interference/` contain source/runtime manifests, full compact
results, audit records, reports and checksums. There are 30/45 neural-receiver
test curve points plus five conventional-reference points per condition.
Each fitted structural model is evaluated through three receiver seeds.
Parameter truth is excluded from fitting and used only for final evaluation.

Energy measurements of the parent Sinkhorn and Flow checkpoints are new
evaluation panels; they do not overwrite the older results or retrain weights.
Per-anchor measurements and exact paired receiver block-loss moments are kept.

Reproduce execution-host audits with:

```bash
python scripts/report_ofdm_followup.py --suite-dir results/ofdm_structural_clean_20261013
python scripts/report_ofdm_followup.py --suite-dir results/ofdm_structural_interference_20261013
```

The local checkpoint paths are recorded by SHA-256. Their bytes and the ignored
official source checkouts must be transferred separately for full replay.
This folder contains no weights, optimizer tensors or upstream source archives.
