# Same-generator WGAN-GP development results

Both clean and intermittent-interference runs completed locally on 14 October
2026. The [protocol](ofdm_wgan_gp_protocol_20261014.md) was written before
scientific execution. [Compact records and curves](evidence/ofdm_gp_20261014/README.md)
retain all four WGAN endpoints, not only the validation-selected result.

## Setup and scope

The WGAN and saved Sinkhorn generators are exactly the same two-head
multiplicative network, with 600,912 parameters and a 256-real latent input.
Their initialization and observed-channel query streams match. The critic
adds 600,241 training-only parameters. Neither model receives hidden fading
or noise labels. Each WGAN schedule consumes 2.56m observed outputs at 40k
input anchors, matching the previous Sinkhorn run. One/five critic updates
per generator update yield 10k/2k generator updates, respectively. This matches
observations, not optimization steps or total training work.

Every endpoint gets three new paired receiver seeds, each trained for 5k
updates. An independent 8192-block physical validation set selects the WGAN
schedule and raw/EMA endpoint at 10 dB. Testing uses 16,384 common physical
blocks at each of 0, 5, 10, 15 and 20 dB Es/N0. All receiver training occurs
at nominal 10 dB. Generator weights for Sinkhorn and structural likelihood
controls are reused, but receivers and test streams are new. Small differences
from the earlier architecture table are therefore expected.

This is one generator seed per schedule and condition. SD below is across
receiver initializations only; it does not estimate generator-seed uncertainty.
Paired Monte Carlo counts and uncertainties are available separately in JSON.

## Physical-test BER at 10 dB

| Receiver training source | Clean mean +/- SD | Interference mean +/- SD |
|---|---:|---:|
| Physical channel | 0.064341 +/- 0.000476 | 0.085176 +/- 0.000387 |
| WGAN-GP, 1 critic, raw | 0.484132 +/- 0.001094 | 0.473669 +/- 0.001142 |
| WGAN-GP, 1 critic, EMA | 0.496159 +/- 0.000802 | 0.487560 +/- 0.000528 |
| WGAN-GP, 5 critics, raw | 0.169196 +/- 0.002426 | 0.216706 +/- 0.001370 |
| WGAN-GP, 5 critics, EMA | 0.414421 +/- 0.005411 | 0.418384 +/- 0.005930 |
| Multiplicative Sinkhorn | 0.068106 +/- 0.000661 | 0.088880 +/- 0.000992 |
| Structural Gaussian | 0.064085 +/- 0.000226 | 0.086300 +/- 0.000772 |
| Structural mixture | Not fitted | 0.084733 +/- 0.000093 |

Validation selects five critics with raw weights in both conditions. Its
validation BER is 0.170048/0.217908 against physical training 0.064204/0.086061.
Both exceed the predeclared maximum excess BER of 0.02. Consequently, this
does **not** establish superiority over an adequate, tuned WGAN baseline.
It establishes that these bounded adversarial schedules do not recover the
useful receiver transfer seen with the same-generator Sinkhorn checkpoint.
The low-parameter structural likelihood controls remain essential references.

![Physical receiver curves](evidence/ofdm_gp_20261014/receiver_curves.png)

## What the auxiliary measurements show

The five-critic raw model has reasonably close block-energy mean and variance:

| Condition/source | Energy mean | Energy variance | Mean conditional SWD |
|---|---:|---:|---:|
| Clean, independent physical samples | 1.09393 | 0.69303 | 0.03927 |
| Clean, WGAN-GP 5/raw | 1.05183 | 0.73064 | 0.15463 |
| Clean, Sinkhorn | 0.95964 | 0.63317 | 0.05574 |
| Interference, independent physical samples | 1.19488 | 0.78604 | 0.04232 |
| Interference, WGAN-GP 5/raw | 1.18534 | 0.88963 | 0.17709 |
| Interference, Sinkhorn | 0.99208 | 0.64826 | 0.06755 |

These use 16 fixed-input QPSK anchors and 1024 outputs per anchor. Independent
analytic-versus-analytic SWD floors are 0.03924 and 0.04220. Matching pooled
energy statistics alone plainly does not establish receiver usefulness. The
conditional SWD gap also remains visible here. No unique failure mechanism
has yet been identified.

EMA reduces WGAN output energy substantially, including mean energy 0.18449
for the clean five-critic endpoint versus 1.05183 for raw weights. Both were
retained precisely to avoid relying on EMA alone. Whether this comes mainly
from lag, averaging moving generator parameterizations, or another training
effect needs a separate controlled check. It is not an established explanation.

Under interference, active-block BER is 0.33230 for WGAN-GP 5/raw, 0.28214 for
Sinkhorn and 0.27368 for physical training. Corresponding inactive-block BER
is 0.20407, 0.06776 and 0.06458. The WGAN gap is not confined to rare active
interference, and Sinkhorn has not eliminated its own active-block gap.

## Cost and verification

Measured, synchronized update times on RTX 5060 Ti / Torch 2.11.0+cu128:

| Training run | Clean seconds | Interference seconds |
|---|---:|---:|
| WGAN-GP, 10k critic + 10k generator updates | 51.57 | 51.69 |
| WGAN-GP, 10k critic + 2k generator updates | 34.41 | 34.71 |
| Saved Sinkhorn, 10k generator updates | 50.83 | 49.96 |

These cover actual complete training updates, including physical queries,
backpropagation, optimizers and EMA. They exclude checkpoint writes, receiver
training and evaluation. The Sinkhorn timing comes from its recorded parent
run. Sampling and sampling-plus-input-backward timings are separately recorded
at batch1/256 with 20 repeats. Same-generator WGAN and Sinkhorn have comparable
inference costs; there is no architectural latency advantage to claim between
them. Batched time per sample must not be called individual-call latency.

Strict audits passed for 43 frozen source/protocol files per condition, 49
checkpoints in total, 225 physical curve rows and 45 validation rows. Twenty
OFDM tests pass on CPU and CUDA. New tests cover WGAN gradient penalty, exact
initialization/query matching and mid-critic-cycle resume. CPU/CUDA smoke and
completed-resume checks pass. No earlier numerical sources or checkpoints
were changed. No dependencies were installed and no cluster job was submitted.

## Next comparison

The [shared phase-structure implementation](ofdm_phase_structure_20261014.md)
now supplies a comparable observation-space prior to Sinkhorn, flow, DDIM and
consistency. Six CPU/CUDA tests cover that adapter, including an unclipped
upstream Heun teacher sampler. Those checks are not performance experiments.

Next declare and execute the phase-structured few-step panel, including a
phase-structured Sinkhorn control and a teacher-quality gate before consistency
distillation. Retain the multiplicative model as a separate architecture arm.
For WGAN, a bounded follow-up should distinguish critic structure from generator
update budget and EMA effects, with explicit extra observation/compute costs.
Use validation and retain failures rather than choosing a new setting from
these test curves. Fresh generator confirmations and bounded transmitter
optimization remain pending. Do not freeze the full HPC campaign yet.
