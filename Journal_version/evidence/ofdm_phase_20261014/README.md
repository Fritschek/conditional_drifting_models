# Phase-structured one/few-step comparison

The [execution protocol](../../ofdm_phase_protocol_20261014.md) defines the
model/data budget, sampling grid, physical receiver evaluation and teacher
gate. Only completed, audited condition records are exported here.

Each exported condition contains `manifest.json`, `results.json`,
`teacher_gate.json`, `audit.json`, `report.md` and their `checksums.json`.
Weights and optimizer states remain in the ignored result directories.
The result records retain every declared sampling endpoint that was run,
including failed endpoints and statistical/physical controls. A teacher gate
failure skips scientific student distillation and is not evidence against
consistency models.

One generator seed per condition; three receiver seeds per endpoint. SD is
receiver-initialization variability. Paired physical block counts and Monte
Carlo uncertainty are separately available. Inputs/observations match across
the four base neural fits. A distilled student's reported cost also includes
its teacher; it does not have the same fitting budget as the direct models.
The saved multiplicative Sinkhorn and structural Gaussian/mixture models are
separate architecture/parametric controls, with validated parent hashes.

Full local checks require the weights and pinned upstream source checkouts:

```bash
python scripts/report_ofdm_phase_panel.py --suite-dir results/ofdm_phase_clean_20261014
python scripts/report_ofdm_phase_panel.py --suite-dir results/ofdm_phase_interference_20261014
```

`Journal_version/figures_src/plot_ofdm_phase_20261014.py` plots all recorded
nominal-SNR endpoints from these compact records. It does not select models
using test performance. Checking exported file hashes verifies record bytes,
not the absent model weights or original training execution.
