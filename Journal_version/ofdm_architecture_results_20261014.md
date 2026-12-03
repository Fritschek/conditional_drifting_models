# OFDM architecture and anchor reuse

This follows the [bounded continuation results](ofdm_followup_results_20261013.md)
and the pre-run [architecture protocol](ofdm_architecture_protocol_20261013.md).
The suite started on 13 October; directory names retain that date. Earlier
numerical sources and completed records remain unchanged.

## Design

Five arms per physical condition, all trained from scratch with the same
normalized K=64 Sinkhorn loss, 10,000 optimizer updates and 2,560,000 observed
channel outputs. Generator seed is 19411. Generic networks have 599,683
(128 latent coordinates) or 599,935 (256 latent coordinates) parameters.
The multiplicative architecture has 600,912 parameters and 256 latent
coordinates, split into independent 128-coordinate inputs for two MLPs:

`Y = X * H_theta(Z_h) + N_theta(Z_n)`.

Multiplication is complex and coordinatewise. Both fading and noise outputs
are learned from observed (x,y) through the same Sinkhorn objective. No true
covariance, PDP, activity labels or noise variance enter these neural models.
The model does receive the multiplicative/additive-independent structure as
an architectural prior. The heads are unrestricted MLPs, not Gaussian models
and not corrections to a supplied analytic channel sampler.

The main architecture comparison uses the two 256-latent fresh-input models.
The 128-latent model controls for the increased latent dimension. Two further
arms repeat the 256-latent comparison using a cyclic bank of 1024 inputs.
Fresh arms draw 40,000 inputs. Every arm has 40,000 anchor visits and 64 fresh
physical outputs per visit. Reuse tests restricted diversity, not additional
diversity above the original fresh-input recipe. It is not a measured-data
test: the bank arms still obtain fresh physical outputs on every visit.

Final EMA is evaluated in every arm, without downstream checkpoint selection.
Three paired receiver seeds use the frozen frequency ResNet and 5000 updates
each. Physical-trained and previously fitted structural-control receivers are
trained again with these same receiver seeds. Test blocks are identical across
receivers. Each SNR has 16,384 physical blocks and 1,835,008 data bits. Curves
hold the nominal-10-dB-trained receivers fixed as physical Es/N0 varies.

## Clean fading

Physical-test BER at 10 dB, mean and sample SD across three receiver seeds:

| Receiver training source | Mean BER | Receiver-seed SD |
|---|---:|---:|
| Physical | 0.062017 | 0.000403 |
| Generic, latent 128, fresh | 0.095775 | 0.000376 |
| Generic, latent 256, fresh | 0.106643 | 0.000799 |
| Multiplicative, latent 256, fresh | 0.066224 | 0.000532 |
| Generic, latent 256, 1024-anchor bank | 0.105407 | 0.000484 |
| Multiplicative, latent 256, 1024-anchor bank | 0.066308 | 0.000056 |
| Structural Gaussian | 0.062185 | 0.000307 |

The matched-latent architecture contrast reduces BER by 0.040419. Increasing
latent size alone does not repair the generic model. Restricting anchors to
1024 changes multiplicative BER by only +0.000084, versus -0.001236 for the
generic model. The single-generator screen therefore supports an architecture
intervention, without evidence here that input reuse is the dominant bottleneck.
It cannot establish equivalence between anchor policies or exclude benefits
from different coverage at other budgets.

For receiver seed 409421, the generic-versus-multiplicative difference is
0.041543 with paired Monte Carlo SE 0.000477. The residual multiplicative gap
to physical training is 0.003834 with paired SE 0.000130. These quantify test
sampling error conditional on the trained models, not generator-seed uncertainty.

The fresh multiplicative model also improves conditional SWD from 0.12223 to
0.05705, versus an independent analytic floor of 0.03845. Its de-rotated
cross-anchor SWD is 0.04132 versus generic 0.12028. Its energy mean/variance
are 0.9597/0.6369 versus generic 0.8593/0.1381 and the analytic floor's
1.1102/0.7305. Above the physical 90th/99th thresholds it gives 1215/117
samples out of 16,384, versus generic 2/0 and analytic-floor 1641/174.
There is still underdispersion; the fitted Gaussian control remains stronger.

## Intermittent interference

The same qualitative result holds when a hidden block-level interferer is
active with probability 0.1. All final models are retained:

| Receiver training source | Mean BER | Receiver-seed SD |
|---|---:|---:|
| Physical | 0.083962 | 0.000269 |
| Generic, latent 128, fresh | 0.116717 | 0.000599 |
| Generic, latent 256, fresh | 0.125854 | 0.000655 |
| Multiplicative, latent 256, fresh | 0.087234 | 0.000216 |
| Generic, latent 256, 1024-anchor bank | 0.125136 | 0.000464 |
| Multiplicative, latent 256, 1024-anchor bank | 0.087120 | 0.000449 |
| Structural Gaussian | 0.085020 | 0.000528 |
| Structural mixture | 0.083949 | 0.000192 |

The matched-latent architecture contrast reduces mean BER by 0.038621.
Restricting anchors changes multiplicative BER by -0.000114. Both
multiplicative arms satisfy the descriptive 0.02 excess-BER gate in both
conditions. This is a preliminary adequacy result, not downstream selection
or evidence of equivalence to the physical channel.

There are 1672 active and 14,712 inactive blocks at the nominal test point.
Mean receiver-seed BER splits are:

| Training source | Inactive blocks | Active blocks |
|---|---:|---:|
| Physical | 0.062718 | 0.270890 |
| Generic, latent 256, fresh | 0.108969 | 0.274424 |
| Multiplicative, latent 256, fresh | 0.065735 | 0.276401 |
| Structural mixture | 0.062783 | 0.270191 |

Most of the overall improvement repairs ordinary blocks. The active-block
point estimate is slightly worse than the generic control. Do not describe
this as improved rare-interference recovery. Energy remains deficient:
multiplicative mean/variance 0.9897/0.6394 versus physical-floor 1.2107/0.8251;
90th/99th exceedance counts 1051/84 versus 1662/171 out of 16,384. Conditional
SWD improves from 0.12877 to 0.06904, versus analytic floor 0.04167. The fitted
mixture remains more faithful and closer to physical-trained receiver utility.

## Scope

This compares conditional architectures under one fixed Sinkhorn recipe. It
does not show a Sinkhorn advantage over other losses given the same prior.
The small likelihood-fitted controls remain strong, cheaper alternatives on
these constructed Gaussian/mixture laws. A final comparison must preserve
those baselines and give relevant neural competitors appropriate structure.
Only receiver optimization is evaluated, so the results do not establish
transmitter-gradient fidelity or learned-constellation performance.

## Verification and handover

Both runs completed locally. Four new tests pass on CPU and CUDA, including
bit-exact interrupted versus uninterrupted training for all three architectures.
CPU/CUDA smoke pipelines and completed resumes pass. The seven structural and
ten application CPU regression tests also pass. No dependencies were installed.
The HPC preflight now includes architecture tests/smoke/resume/audit, but it has
not been submitted. No full cluster campaign or Git commit was made.

The clean audit verifies 42 source/protocol hashes, 26 checkpoints and 105
receiver curve points. Interference verifies 42 hashes, 29 checkpoints and
120 points. Both verify output/anchor counts, final update budgets, capacity,
activity decomposition and paired block-statistic arithmetic. Completed
scientific resumes verify existing results without retraining. Earlier
structural/continuation source audits still pass.

[Compact evidence](evidence/ofdm_architecture_20261013/README.md),
[all-arm comparison](evidence/ofdm_architecture_20261013/architecture.png), and
[receiver curves](evidence/ofdm_architecture_20261013/receiver_curves.png) are
available. The figures were visually checked. Tensor weights remain in ignored
local results; compact exports have file checksums. No submitted manuscript
or previous experimental source was changed.

The architecture screen is complete; do not rerun the earlier 40k generic
continuations as the next step. Before a final cluster matrix:

1. Carry the multiplicative architecture forward as a candidate and retain
   the structural Gaussian/mixture controls. Confirm the candidate with unused
   generator seeds before making population-level performance claims.
2. Give relevant competing neural methods comparable structural information.
   In particular, a WGAN can use exactly this generator. A fair flow/diffusion
   adaptation needs its own explicit observed-pair protocol, without access to
   true latent channel states. Do not compare this prior only against generic
   competitors and attribute the gain to the Sinkhorn loss.
3. Evaluate bounded learned-constellation optimization and gradient utility
   separately. Receiver-only transfer has improved; transmitter utility is
   still untested here. Retain active-block statistics and residual energy
   mismatch rather than treating the overall BER gate as complete fidelity.

The separate common-input SSPA WGAN adequacy task remains pending. No final
all-family scientific configuration is frozen by this local mechanism screen.
