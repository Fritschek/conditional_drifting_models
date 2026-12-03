# Research evidence

## Same-generator WGAN-GP, 14 October

[Results](../ofdm_gp_results_20261014.md) and
[compact records/curves](ofdm_gp_20261014/README.md) cover the completed
clean/interference comparison. Both one/five-critic schedules and raw/EMA
weights are retained. Validation-selected WGAN configurations fail the
adequacy threshold; these are development findings, not a final loss-family
ranking. Audits verify 225 physical-test rows, 45 validation rows and 49 local
checkpoints. No weights are included in the portable exports. The separate
phase-structured fast-model adapter has passing CPU/CUDA tests but no
full-budget performance results yet.

## Architecture/reuse screen, 13--14 October

[Results](../ofdm_architecture_results_20261014.md) and
[compact records/figures](ofdm_architecture_20261013/README.md) cover ten
matched-budget neural generator runs and 45 paired receiver fits across clean
and interference OFDM, including physical and structural controls. All 225
physical curve points pass the source/checkpoint/statistics audits. The
multiplicative architecture gives a large receiver-utility gain under the same
K64 Sinkhorn recipe; latent-size and restricted-anchor controls are retained.
This is one generator seed per arm, not a final multi-seed family comparison.
No model weights are included in the compact records.

## Structural controls and budget continuations, 13 October

[Results](../ofdm_followup_results_20261013.md),
[structural-control records](ofdm_structural_20261013/README.md), and
[continuation records and figure](ofdm_budget_20261013/README.md) cover three
observed-pair structural fits and the clean/interference 10k/20k/40k
Sinkhorn/Flow trajectories. All runs and source/checkpoint/count audits
completed. Each fitted model or endpoint has three paired receiver seeds.
Structural controls recover physical-trained performance; the generic
trajectories do not pass the predeclared adequacy gate. Weights remain local.

## Local application pilots, 13 October

[Results](../application_local_results_20261013.md) and
[compact records](application_local_20261013/README.md) cover the completed
common-input SSPA comparison, post-hoc saved-codebook check, and clean plus
intermittent-interference 64-subcarrier OFDM pilots. There are 27 SSPA and 70
OFDM physical curve points; all main suite source/checkpoint audits pass.
Weights remain local. This is a development round, with explicit baseline
adequacy gates before a final cluster campaign.

## Independent follow-up audit, 13 October

[Assessment](../coverage_followup_assessment_20261013.md),
[audit records](coverage_followup_independent_audit_20261013.json), and
[generator-block figure](coverage_followup_assessment_20261013.png) independently
check the replication and sampler summaries. The audit verifies ten exported
files, 40 local frozen sources, 135 physical curve points and 270 paired
discordance records. Run
`python3 Journal_version/figures_src/audit_coverage_followup_20261013.py`.
It does not rerun training or verify absent checkpoint/raw-gradient tensors.
Frozen compact exports and their checksums remain unchanged.

## Coverage replication and saved samplers, 13 October

[Compact records](coverage_followup_20261013/README.md) and
[results](../coverage_followup_results_20261013.md) cover 12 fresh generators,
45 AEs, 135 physical-channel curve points and six saved-checkpoint sampler
settings. All final local audits passed. The export contains JSON/CSV/Markdown
only, with SHA-256 checksums; training and tensor checkpoints remain local.
Verify with `python3 scripts/export_coverage_followup.py --verify-only`.
The prior single-generator coverage pilot below is now supplemented by three
fresh generator replicas, with mixed individual AE outcomes retained.

## Independent application and coverage audit, 12 October

[Audit records](application_coverage_independent_audit_20261012.json) and
[assessment](../application_coverage_assessment_20261012.md) verify the two
compact archive hashes, all 30 archived files, 35 local source hashes, provenance,
66 main curve points, inherited controls, codebook power and per-message errors.
Regenerate with `python3 Journal_version/figures_src/audit_application_coverage_20261012.py`.
This is a portable-record audit, not a GPU or checkpoint rerun; neither compact
archive contains model weights. October 10–11 stability conclusions use tracked
reports and inspected code because their new raw bundles are absent here.

## Current handoff, 12 October

Start with [the handover](../resubmission_handover.md) and
[the status index](../experiment_status_20261011.md). The completed local round
is ready for analysis; no simulation is running. Earlier reports and archived
source snapshots describe their original execution state, not the current queue.

- [Fresh-start replication](../sspa_fresh_results_20261011.md):
  report tracked; checkpoint archive `sspa_fresh_evidence_20261011.tar.gz`
  retained locally, not included in Git.
- [Component isolation](../sspa_component_results_20261011.md):
  report tracked; checkpoint archive `sspa_components_evidence_20261011.tar.gz`
  retained locally, not included in Git.
- [AWGN baseline development](../fast_baseline_development_results_20261012.md):
  figures and summary in `fast_baseline_development_20261012/`.
- [Six-family SSPA pilot](../fast_sspa_application_results_20261012.md):
  `fast_sspa_application_20261012/` and its matching evidence archive.
- [Input-coverage intervention](../sspa_input_coverage_results_20261012.md):
  `sspa_input_coverage_20261012/` and its matching evidence archive.

The SSPA family comparison and coverage intervention each use one generator
seed. Multiple downstream AE initializations do not constitute independent
generator replicas. These are development studies, not final model rankings.

The full `results/` tree remains ignored by Git. The component, fresh-start,
intervention and solver-replay checkpoint archives from 10--11 October are also
local-only, along with the component/fresh-start checksum sidecars. Historical
reports retain their archive names and reproduction commands; obtain those
archives separately if checkpoint-level replay is needed. Earlier archives
already committed before this handoff have not been removed from Git history.
The new application/coverage reports do not constitute a complete checkpoint backup.
Restore only an archive's `results/` entries when following its reproduction
instructions, so historical source snapshots do not overwrite current code.

## Independent full-budget assessment

`sspa_full_budget_independent_audit_20261010.json` records the independent report
regeneration, numerical-source hashes, checkpoint/parent-byte verification,
policy summaries, variance ratios and post-hoc transition brackets. It is a
saved-evidence audit; GPU training, internal Torch checkpoint tensors and the
execution host's tests were not rerun. See the
[assessment](../sspa_full_budget_assessment_20261010.md) for scope and next steps.

## Full-budget SSPA stability experiment

`sspa_full_budget_evidence_20261010.tar.gz` contains all nine completed
390,720-update trajectories: 234 scheduled checkpoints, latest-state copies,
complete training/validation records, strict aggregation, continuation audit,
all 702 exploratory derivative records, figures, numerical source/test snapshots,
and the frozen protocol and result note. Degraded models and unconverged
reference checks are retained. This is research evidence, not a standalone
training repository or a public-code release.

Size: 97,451,901 bytes (about 93 MiB); all 315 files verified byte-for-byte against
their local inputs. The archive is below GitHub's 100 MiB per-file limit.

SHA-256: `e093ff6aaa82e8b7eacc7d9040d4746aedc36a6b3aec5b722d85e4f8c9782ad9`

```bash
tar -xzf Journal_version/evidence/sspa_full_budget_evidence_20261010.tar.gz --keep-old-files results/
```

Restore only `results/` to avoid replacing current code with archived snapshots.
The full-suite report is self-contained in this archive. To rerun the
parent-comparison audit, also restore `sspa_30k_evidence_20261010.tar.gz`; the
earlier short archive is needed only to audit the 30k suite against its own parent
or reconstruct the complete earlier lineage. Existing files are preserved by
`--keep-old-files`, with tar reporting a nonzero exit status for skipped files.

See [the full-budget findings](../sspa_full_budget_results_20261010.md). All nine
trajectories deteriorate late; common epsilon alone is not a stability fix. The
next solver interventions described there are proposals, not completed work.

## SSPA continuation to 30k and historical histories

`sspa_30k_evidence_20261010.tar.gz` contains all nine extended trajectories,
72 scheduled checkpoints (including inherited states), latest-state copies,
validation/training traces, the continuation audit, reports/figures, source and
test snapshots, and the frozen protocol/result notes. It also includes the
16,000 historical epoch records extracted from the 100 old full-budget states.
Historical model weights are not duplicated in this archive.

Size: 21,926,669 bytes (about 22 MB); all 148 files verified against local inputs.

SHA-256: `8883046f5ce162e9abf57dbe8478a75849ed77e46e45f9e426d7dd14ef9031d6`

```bash
tar -xzf Journal_version/evidence/sspa_30k_evidence_20261010.tar.gz --keep-old-files results/
```

The new report is reproducible from this archive. For the parent-comparison
audit or exact continuation/resume, also restore the original
`sspa_trajectory_evidence_20261010.tar.gz` described below, which supplies the
parent manifest, records and original checkpoint paths. Restore only `results/`
to avoid replacing current source with snapshots. Exact resume remains strict
about configuration, numerical source, Torch version/device and recorded paths.

See the [30k findings](../sspa_30k_results_20261010.md) and
[historical-history interpretation](../sspa_historical_training_20261010.md).
The 30k archive remains a historical snapshot. Its completed 390,720-update
continuation is documented in the [full-budget report](../sspa_full_budget_results_20261010.md).

## Bounded SSPA training trajectories

`sspa_trajectory_evidence_20261010.tar.gz` contains all nine 4,800-update runs,
54 scheduled training checkpoints plus latest-state copies, validation and
training records, the paired-checkpoint audit, initial-cloud numerical probe,
plots, source snapshots, tests, protocol and result note. The separate 100-update
resource profile is included under its own directory, not pooled with the runs.
Size: 15,579,619 bytes (about 15 MB); 129 files verified against the local inputs.

SHA-256: `35607b48186a2c41396310ca052830331dfb48dfe69e5aac2b2562cb7cb9eafd`

```bash
tar -xzf Journal_version/evidence/sspa_trajectory_evidence_20261010.tar.gz --keep-old-files results/
```

This restores evidence without replacing current source. Unlike the older metric
archives, this one includes the new training states needed for continuation.
It supplements this repository rather than constituting a standalone codebase.
See [the findings and reproduction commands](../sspa_trajectory_results_20261010.md).
The short trajectories do not establish long-budget stability or SER/BER quality.

## Transport-reference audit

`transport_reference_evidence_20261010.tar.gz` contains the final small P1a
transport panel, all input clouds and saved couplings, gradient/equilibrium checks,
policy tables, reference source, optional production diagnostics, tests and notes.
The superseded first development run is excluded. The archive is about 335 KB.

SHA-256: `d01cd4052d420ab5681b169f55c7ff4deebd2872e0057e1f9c286b88d262e5b1`

```bash
tar -xzf Journal_version/evidence/transport_reference_evidence_20261010.tar.gz --keep-old-files results/
```

This restores result files without replacing current code. See the
[result note](../transport_reference_results_20261010.md) for the explicit
nonconverged reference case, scope limitations and reproduction commands.
No training checkpoints are needed for this small synthetic audit.

## Independent learned-gate audit, 10 October

`learned_metric_gate_independent_audit_20261010.json` records independent NumPy
checks of the saved sufficient statistics, summary CSVs and frozen contrasts,
plus explicitly post-hoc kernel-section and operator summaries. It is separate
from the original experiment archive and does not alter the frozen protocol.
After restoring that archive, regenerate it with a NumPy-enabled Python:

```bash
python Journal_version/figures_src/audit_learned_metric_gate_records.py
```

This does not rerun simulator sampling or the Torch tests. See the
[independent assessment](../learned_metric_gate_assessment_20261010.md) for scope.

## Same-input learned-model test

`learned_metric_gate_evidence_20261009.tar.gz` contains the completed SSPA
N=512/2048 panel's per-repeat scores, split matrices, task-gradient vectors,
manifest, all report tables/contrasts, source snapshots, protocol, and result note.
It is about 3.7 MB and is outside the ignored results tree.

SHA-256: `84a437a2007eacf7265b8b41da8215a671c398f18730ed735e96526e6e689835`

The archive reproduces report aggregation. Large individual-output/Jacobian `.pt`
files and pretrained checkpoints are excluded and remain on the execution host.
It is not a standalone training repository. Restore only the result directories
without overwriting current code or existing results:

```bash
tar -xzf Journal_version/evidence/learned_metric_gate_evidence_20261009.tar.gz --keep-old-files results/
```

See [the result note](../learned_metric_gate_results_20261009.md) for the frozen
decision rule, complete negative finding, scope limitations, and reproduction.

## Earlier controls and pilots

`metric_research_evidence_20261009.tar.gz` contains the completed October
metric experiments, raw records, gradient tensors, figures and source snapshots.
Training checkpoints are excluded. The archive is not covered by `.gitignore`.

SHA-256: `8eea91e2a70329e74f5930df174ca070270eef23cd05ce704eaceed54bef4c9a`

From the repository root, restore only the result files with:

```bash
tar -xzf Journal_version/evidence/metric_research_evidence_20261009.tar.gz --keep-old-files results/
```

This leaves current source files and research notes untouched. Existing result
files are preserved; tar reports a nonzero exit status for files it skips.
The archived notes and source snapshots describe the state when the experiments
ran. Use the current notes under `Journal_version` for subsequent updates.
