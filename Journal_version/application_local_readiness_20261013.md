# Local development readiness

**Current comparison status, 14 October:** the
[same-generator WGAN-GP development panel](ofdm_gp_results_20261014.md) is
complete and audited in both conditions. Its selected WGAN endpoints fail
adequacy, so additional baseline development is required. The
[phase-structured Sinkhorn/flow/DDIM/consistency adapter](ofdm_phase_structure_20261014.md)
passes six CPU/CUDA tests, including an unclipped iterative teacher sampler.
Full performance runs for that panel are still pending. All twenty focused
OFDM tests pass locally. The cluster preflight was extended without running
jobs or installing dependencies. No simulation remains running.

**Latest, 14 October:** the [architecture/reuse screen](ofdm_architecture_results_20261014.md)
is complete. The multiplicative Sinkhorn generator approaches physical-trained
receiver utility in both OFDM conditions at the same observed-output budget
and near-matched capacity. Increasing latent size alone does not help. The
1024-anchor reuse test has little effect on the multiplicative result. One
generator seed is insufficient for a final ranking, and fitted structural
controls remain stronger. Next compare competitors with comparable priors,
confirm unused generator seeds, and test bounded transmitter optimization.
No simulation is running. The HPC preflight includes the new architecture
checks, without submitting a campaign or changing dependencies.

**Earlier follow-up:** the assessment's structural controls and 10k/20k/40k continuations
are [complete and audited](ofdm_followup_results_20261013.md). Structural
controls pass the receiver gate; neither generic family passes in either
condition, even at 40k. Paired block statistics and fuller energy measurements
are implemented. These findings motivated the now-completed
controlled architecture/input-anchor intervention. The chronological preparation below is
retained; its assessment queue has now been executed except the secondary
SSPA WGAN and learned-constellation tasks.

This follows the [13 October assessment](coverage_followup_assessment_20261013.md)
and the accepted OFDM plus intermittent-interference recommendation. The
[new frozen protocol](application_local_protocol_20261013.md) defines the runs.
The historical calibration and coverage results are preserved.

The subsequent [independent application assessment](application_local_assessment_20261013.md)
now governs the next steps. Its portable audit was reproduced on the execution
host: 97 curve points, 108 SSPA paired comparisons and 47 source/protocol hashes
pass. This check did not rerun training or overwrite the independent audit.
The earlier receiver exports were present locally but hidden from Git by a
nested `results/` directory. Byte-identical JSON copies now sit directly under
`evidence/application_local_20261013/receivers/`, with checksums and no weights.

## Implemented and verified

- Independent SSPA input-Eb/N0/real-noise contract. The prior physical noise is
  retained under explicit corrected labels, rather than silently doubled.
- All-family common-input trainer: Gaussian, WGAN, Sinkhorn, Flow, DDIM and
  counted EDM-to-consistency distillation. Both teacher and student use the
  common law. Flow-32/128 and DDIM-20/50 have separate downstream training.
- Joint 128-real-coordinate OFDM simulator with Gaussian TDL-C-profile taps,
  fixed pilots, fractional delays and optional hidden block interference.
- Learned full Gaussian and full two-component Gaussian-mixture baselines.
  The latter learns input-independent mixture probabilities without state labels.
- Physical BER/SER/block-error evaluation, activity-stratified counts,
  cross-covariance/tail checks, conventional pilot-LMMSE reference, and a
  separate learned-constellation mode.
- Checkpoint identity/source guards, optimizer/RNG resume, counted teacher
  pretraining, actual timing and strict completed-grid reporting.

Ten new CPU tests and ten CUDA tests pass. Full smoke pipelines pass for
all six SSPA families and all seven supported OFDM families. OFDM CUDA smoke
also exercises learned-constellation training. Completed CUDA resumes verify
the existing result/checkpoint hashes without changing outputs. The reports
audit 27 SSPA curve points and nine OFDM smoke curve points. Smoke outcomes
are not scientific performance results.

The profile was retrieved from the pinned Sionna v1.2.2 JSON. All 24 delays and
power entries match the implemented constants. Upstream file SHA-256:
`6dea193df23e9c4ea83c6ba4427f97651a12ceb1d2c511757d31c849c57829ea`.
No Sionna dependency was installed. Gaussian block taps are an explicit choice,
not a claim to reproduce Sionna's finite-sinusoid fading trajectories.

## Execution status

The full one-seed common-coverage development run completed at
`results/common_coverage_9301/`, including all 27 curve points. The clean OFDM
and interference OFDM pilots each completed with 35 curve points.
See [results and interpretation](application_local_results_20261013.md).
GPU experiments run serially to avoid concurrent experimental GPU load.

The initial OFDM MLP receiver was inadequate even with physical-channel
training. Its full surrogate campaign was not launched. The separate
[frequency-receiver version](ofdm_receiver_gate_20261013.md) improves the
reference substantially and uses 10k generator updates, beyond the inherited
5k Sinkhorn warmup. This is still a development budget, not a convergence
claim. New architecture/budget experiments must use distinct records and
protocol versions, leaving these completed runs unchanged.

## Before a cluster campaign

The scripts are testable locally; scientific cluster readiness is still gated
on the full development results. Inspect the clean/interference receiver
references, common-input baseline behavior and whole-block covariance before
freezing final models. In particular, the common-input SSPA WGAN is weak and
the full Gaussian OFDM covariance heads underperform on an exactly Gaussian
control law. Neither should be frozen as a competitive baseline without a
bounded adequacy check. Run the learned-constellation performance study only
after the receiver-only pipeline is useful; its gradient smoke is already done.

HPC environment compatibility must be checked on the existing cluster Torch
stack without automatic package upgrades. `hpc/slurm_application_preflight.sh`
provides a GPU-only, 20-minute environment/test/smoke/resume check using the
existing module setup. It performs no downloads or package changes. This is
not the final campaign submission script. New official-source checkouts are
local ignored artifacts and must be transferred or fetched at their pinned
commits before running. No HPC job was submitted and no final multi-seed
campaign has been declared ready.

## Assessment queue and remaining decisions

1. Keep the calibration and input law fixed. Do not repeat the completed
   coverage replication or relabel historical records in place.
2. Repair measurement exports in a new evaluation version: paired block-error
   products or per-block counts, energy means/variances/quantiles, per-anchor
   metrics and generator learning traces. Preserve the current records.
   Sinkhorn has only one of 4096 samples above the physical 90th-percentile
   energy threshold in each OFDM condition. Covariance/floor ratios near one
   are not acceptance criteria. Check pilot-marginal and QPSK de-rotation
   invariance as distributional properties, not sample-Jacobian constraints.
3. Fit the OFDM structural controls first: a shared learned complex covariance
   factor with multiplicative input structure and positive learned observation
   noise. Use a two-noise-state model with ordered variances and learned
   activity probability for interference. Do not supply true covariance,
   taps or activity labels to fitting. Toeplitz structure is optional, not
   required for this first control. Report the smaller parameter count
   honestly. The existing dense heads have an exact representation obstruction
   on the continuous input component (69/68 hidden coordinates for 112 free
   inputs); longer training alone cannot remove it. This proof does not give
   a quantitative BER lower bound or apply directly to the finite QPSK set.
4. Declare a 10k/20k/40k continuation for Sinkhorn and Flow at seed 9401 in both
   conditions, batch 256, retaining K64 and Flow-32. Preserve the existing
   10k endpoint through an explicit child protocol, not edited checkpoint
   identities. Fix validation streams, receiver seeds, the primary 10 dB
   endpoint and a common selection rule before running. Record oracle outputs,
   distinct anchors and actual training time: equal output budgets currently
   give Sinkhorn 40k anchors at 10k updates versus 2.56m for Flow. Test whether
   energy tails and receiver transfer improve together before replication.

The bounded common-input SSPA WGAN adequacy check remains secondary, including
raw versus EMA weights and counted critic steps. Exact physical decoding of
saved codebooks is already complete and should not be repeated as missing work.
Full learned-constellation performance follows the receiver gate, with metrics
at the learned waveform. The present receiver-only OFDM gap cannot be assigned
to input-gradient error, because those updates never differentiate with respect
to the transmitted input. The assessment's posterior-risk bound is useful for
structural models; it is not yet a score for arbitrary implicit generators.

Only after these gates should we freeze the multi-seed campaign, uncertainty
calculation and task packing (at most 32 array tasks). Passing a smoke test or
an exact-count audit does not establish that a comparator has converged.
