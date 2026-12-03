# OFDM architecture/reuse screen

The [protocol](../../ofdm_architecture_protocol_20261013.md) fixes five neural
generator arms per clean/interference condition. The
[interpretation](../../ofdm_architecture_results_20261014.md) separates the
architecture contrast, latent-size control and restricted-anchor comparison.
The suite started on 13 October; its final interpretation is dated 14 October.

Each condition exports `manifest.json`, `results.json`, `audit.json`,
`report.md` and `checksums.json`. The records include generator query counts,
actual update timings, receiver histories, five-point physical BER/SER/BLER
curves, activity splits, all receiver-pair block statistics, and conditional
SWD/energy/invariance panels with independent analytic floors. There is one
generator seed per arm and three paired receiver seeds. The final EMA is
reported without checkpoint selection on downstream performance.

Local weights are under `results/ofdm_architecture_{condition}_20261013/`.
No model tensors or optimizer state are included here. Structural-control
weights are reused from the previous observed-pair fits and identified by
hash in each manifest; their receivers are trained with the new paired seeds.

Local full audit and compact export:

```bash
python3 scripts/report_ofdm_architecture_screen.py \
  --suite-dir results/ofdm_architecture_clean_20261013 \
  --export-dir Journal_version/evidence/ofdm_architecture_20261013/clean
python3 scripts/report_ofdm_architecture_screen.py \
  --suite-dir results/ofdm_architecture_interference_20261013 \
  --export-dir Journal_version/evidence/ofdm_architecture_20261013/interference
```

The full audit verifies local source/checkpoint bytes as well as accounting
and paired statistics. A recipient without weights can verify the compact
file checksums and recompute the reported metrics from JSON, but cannot verify
the absent tensor bytes. The plotting script reads only these compact records:

```bash
/home/rick/.local/share/mamba/envs/ml/bin/python \
  Journal_version/figures_src/plot_ofdm_architecture_20261013.py
```

`architecture.png` shows all arms at 10 dB with receiver-seed SD.
`receiver_curves.png` shows the fresh-input arms and structural controls across
physical SNR. These are fixed nominal-SNR-trained receiver tests, not receiver
retraining at every SNR. Both figures also have vector SVG copies.
