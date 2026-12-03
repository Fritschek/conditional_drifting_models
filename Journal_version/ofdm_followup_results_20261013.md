# OFDM structural controls and bounded continuation

**Subsequent work:** the [architecture/reuse screen](ofdm_architecture_results_20261014.md)
has now completed. It implements the bounded intervention proposed at the end
of this report. See that report for the current next steps; the earlier
structural and generic-continuation records below remain unchanged.

This follows the [independent local assessment](application_local_assessment_20261013.md).
The [structural protocol](ofdm_structural_protocol_20261013.md) and
[continuation protocol](ofdm_budget_continuation_protocol_20261013.md) were written
before their respective full runs. Earlier numerical sources and records are
unchanged. No package installation, HPC submission or commit was performed.

## Structural controls completed

Fit only observed input/output pairs: 65,536 initialization pairs plus 2000
updates of 128 pairs, totaling 321,536 training observations per fit. Checkpoint
selection uses 8192 separate fixed validation pairs and minimum complex Gaussian
or mixture NLL. The model does not receive taps, activity labels, true covariance
or PDP during fitting. Post-fit covariance comparison uses the truth only for
evaluation. Every fitted model trains the same frequency receiver from three
paired initializations. This is one fitted-model seed, not three generator seeds.

At 10 dB Es/N0, each receiver is tested on the same 16,384 physical blocks:

| Condition | Receiver training source | Mean BER | Receiver-seed SD |
|---|---|---:|---:|
| Clean | Physical channel | 0.0637140 | 0.0003516 |
| Clean | Structural Gaussian | 0.0634039 | 0.0001726 |
| Interference | Physical channel | 0.0850198 | 0.0002695 |
| Interference | Structural Gaussian | 0.0859413 | 0.0002684 |
| Interference | Structural mixture | 0.0850256 | 0.0005916 |

Both specified controls pass the preliminary 0.02 absolute BER-gap gate.
The small numerical differences do not establish superiority over physical
training. The Gaussian control is also close under interference despite its
misspecified single-noise-state law. This receiver task therefore does not
currently establish a large downstream need for the mixture.

The controls use 8193 parameters (Gaussian) or 8195 (mixture), rather than
padding the model to 600k. The clean covariance relative Frobenius error is
0.735%, and the learned complex noise variance is 0.09892 versus physical 0.1.
Under interference the mixture learns noise levels 0.09927 and 1.05758, with
activity probability 0.10159, versus physical 0.1/1.1 and 0.1. Its covariance
error is 0.898%. Selected update counts are 500 (clean Gaussian), 1250
(interference Gaussian) and 2000 (mixture). The mixture validation curve is
still improving slightly at its final checkpoint; this is a useful control,
not an assertion of globally optimal likelihood fitting.

These results resolve the earlier dense-head baseline defect for this control
study. The laws were deliberately constructed to lie in the structural model
families. High dimension alone does not demonstrate that a generic neural
generator is necessary. The structural prior and smaller observation budget
must be stated in any comparison.

## Saved-model energy measurements

A larger independent panel of 16 anchors and 1024 samples per anchor confirms
the missing energy variation in the existing final-EMA generators. Clean case:

| Source | Mean block energy | Energy variance | Above physical 90th threshold |
|---|---:|---:|---:|
| Independent physical floor | 1.10575 | 0.71351 | 1600/16384 |
| Structural Gaussian | 1.10107 | 0.72253 | 1616/16384 |
| Parent Sinkhorn | 0.83489 | 0.15008 | 2/16384 |
| Parent Flow-32 | 0.63858 | 0.06628 | 6/16384 |

Under interference the physical energy mean/variance is 1.20339/0.80535,
versus Sinkhorn 0.86869/0.15593 and Flow 0.67111/0.05884. Their physical
90th-threshold exceedance counts are 0 and 5 out of 16,384. Structural mixture
gives 1.21193/0.83299 and 1681 exceedances, versus the physical floor's 1627.
The failures involve both low mean energy and insufficient energy variation.
No particular optimization mechanism is established from this observation.

Per-anchor quantiles, SWD/floors, pilot-marginal and de-rotated invariance scores
are retained, not only these pooled summaries. Invariance is a distributional
property, not a requirement on fixed-latent samples or their input Jacobians.

## Checks and exports

Seven focused tests pass on CPU and CUDA. They include complex-versus-real
likelihood agreement, shared-state mixture moments, physical-pair initialization,
input gradients, paired block statistics, exact completed-fit resume, and
continuation versus uninterrupted model updates for Sinkhorn and Flow.
CPU/CUDA complete structural smoke pipelines and completed resumes pass.

Strict local audits verify 30 clean and 45 interference neural-receiver curve
points, plus five conventional-reference points per condition. They verify all
41 recorded source/protocol hashes and 7/11 checkpoint bytes respectively.
Compact records are in [the evidence folder](evidence/ofdm_structural_20261013/README.md).
Paired block-difference sums and squared sums support conditional Monte Carlo
SEs; these are separate from receiver-seed spread and absent generator-seed
uncertainty. No model weights are exported to Git.

## Continuations completed

Both clean and interference Sinkhorn/Flow 10k/20k/40k continuations completed
serially on local CUDA. Training preserves the parent states and original
algorithm settings; only the child stopping target changes. Three new paired
receiver initializations per endpoint use independent validation/test streams.

Clean mean physical BER at 10 dB (three receiver seeds):

| Generator updates | Sinkhorn | Flow-32 |
|---|---:|---:|
| 10k | 0.1078753 | 0.1034539 |
| 20k | 0.1057786 | 0.1041946 |
| 40k | 0.1031225 | 0.1041627 |

The paired physical-trained mean is 0.0631935. Receiver-seed SDs are retained
in the exported report. No endpoint passes the predeclared validation gate.
At 40k, Sinkhorn's 90th-percentile energy exceedance improves to 1428/16384
versus the independent physical floor's 1624, but its 99th-percentile count
is only 3 versus 165. Its energy mean/variance improves to 0.95970/0.62626.
Flow's mean/variance is 0.77739/0.13613 at 40k, with 39/0 exceedances.

The QPSK de-rotated cross-anchor SWD remains 0.0913 for Sinkhorn and 0.1275
for Flow at 40k, versus the physical finite-sample reference of 0.0424. This
indicates remaining input-dependent distribution differences after de-rotation,
but is not a causal attribution of the receiver gap. More training repairs
part of Sinkhorn's energy distribution without comparable receiver recovery.
The clean data therefore do not support simply replicating the same setup at
40k as an adequate final campaign.

With 1024 samples per anchor, mean conditional SWD/floor is 2.87/2.36/2.24
for Sinkhorn at 10k/20k/40k, and 4.11/3.60/3.54 for Flow. The shared analytic
floor is 0.04158. Larger panels expose mismatch obscured by the noisier
256-sample floor in the first pilot; the ratio is a resolution reference,
not an acceptance tolerance. This comparison also changes anchor/projection
draws, so it is not an isolated sample-count ablation.

All six clean endpoints pass the result/source/checkpoint audit: 105 physical
receiver curve points, 42 source/protocol hashes and 29 child checkpoints.

Interference mean physical BER at 10 dB (three receiver seeds):

| Generator updates | Sinkhorn | Flow-32 |
|---|---:|---:|
| 10k | 0.1274612 | 0.1225141 |
| 20k | 0.1276877 | 0.1217379 |
| 40k | 0.1324432 | 0.1227560 |

The physical-trained mean is 0.0842892. No endpoint passes validation here
either. Sinkhorn's energy 90th-threshold exceedance grows from 0 to 1315/16384,
versus the floor's 1649, while the 99th count is only 4 versus 180 at 40k.
Conditional SWD/floor improves from 2.85 to 2.16, yet receiver BER worsens.
Thus the relation between selected distribution summaries and utility remains
mixed even along one actual optimizer trajectory, not only across model families.
It does not establish which mismatch caused the receiver deterioration.

The interference audit also verifies 105 test points, 42 source/protocol hashes
and 29 child checkpoints. Both conditions additionally retain 21 nominal
validation rows. Completed interference resume verifies unchanged outputs and
weights. All simulations have finished.

[Trajectory figure](evidence/ofdm_budget_20261013/trajectories.png) and
[compact continuation records](evidence/ofdm_budget_20261013/README.md) are
available. Error bars show receiver-seed SD, not generator-seed uncertainty.
Per-method/cross-method block counts permit separate conditional Monte Carlo
uncertainty. Each family/condition still has just one generator trajectory.

## Decision and next work

The assessment's structural controls, paired uncertainty export, fuller
energy/anchor measurements and bounded convergence study are now completed.
The preliminary receiver export omission is fixed. These are not pending
reruns. The HPC preflight now includes the new structural/continuation tests
and structural smoke/resume/audit, without installations or upgrades; it has
not been submitted on the cluster.

Do not freeze the full scientific campaign from these generic generators.
The clean control and interference mixture demonstrate that the receiver task
can be reproduced from observed-pair fitting; increasing the current generic
generator budget fourfold does not achieve it. The next bounded intervention
should isolate input-dependent representation/architecture from input-anchor
diversity, retaining a generic control and the fitted structural controls.
Do not treat the energy tail as a sufficient model selector: its improvement
already fails to guarantee receiver improvement here. The assessment's
receiver-only/input-gradient distinction continues to apply.

The common-input SSPA WGAN adequacy check is still a separate, secondary task.
Full learned-constellation performance and final multi-generator-seed
confirmation remain pending. No new family has been declared superior, no
checkpoint selected by test BER, and no cluster campaign or Git commit was made.
