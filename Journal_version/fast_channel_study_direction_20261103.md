# Fast generative wireless channel simulators

Agreed direction, 3 November 2026. This supersedes earlier Sinkhorn-led
positioning and next-action recommendations. Frozen experiment protocols,
numerical sources and results remain unchanged.

## Working title and question

**Fast Generative Wireless Channel Simulators: Structure, Fidelity, and
Communication Performance**

Which fast generative models produce useful wireless channel simulators,
under what structural assumptions, and at what computational cost?

Frame the journal as an application-led comparative experimental study, not
a survey or a claim of universal state-of-the-art performance. Sinkhorn
drifting is one candidate alongside consistency, few-step flow and diffusion,
WGAN, and fitted statistical models. Conditioning and multiplicative physics
are not claimed as new contributions.

## Intended contributions

1. Controlled comparisons with explicit capacity, observation, input-coverage,
   full training-cost and inference-cost accounting. Include teacher training,
   distillation and critic work. Distinguish matched-architecture comparisons
   from comparisons between practical systems with different architectures.
2. Evidence on when wireless structure and block dependence matter more than
   the training objective. Retain generic-versus-structured comparisons and
   strong Gaussian/mixture controls, including when they outperform neural models.
3. Communication utility measured through receiver transfer and, separately,
   transmitter optimization. Distribution metrics and expected-loss gradient
   checks serve complementary purposes; receiver-only training cannot establish
   transmitter-gradient fidelity.

These are research questions and intended contributions, not completed claims.

## Current evidence

The clean phase-structured panel finished on 14 October. Its audit on
3 November verified 46 source hashes, 50 checkpoints and 225 test rows.
Local report: `results/ofdm_phase_clean_20261014/report.md`.

At 10 dB, physical-test BER after receiver training is 0.063266 for physical
training, 0.063201 for the structural Gaussian, 0.063215 for DDIM-5, 0.063758
for flow-4, 0.066027 for consistency-1, 0.067224 for multiplicative Sinkhorn,
and 0.074165 for phase-structured Sinkhorn. These are development results
with one generator seed and three receiver seeds. Small numerical differences
near the physical reference do not establish superiority.

Fast competitors now work well in this control setting. More sampling steps
sometimes worsen transfer; retain all endpoints and investigate this behavior.
Do not choose final sampling configurations using the physical test results.
Consistency includes additional teacher/student observations and training cost.

The earlier same-generator WGAN-GP screen failed its validation adequacy gate
in both conditions. It is unfinished baseline development, not evidence of a
definitive Sinkhorn advantage. The phase-structured interference panel has not
started. No simulation is running as of this status check.

## Next experiments and decisions

1. Complete the frozen phase-structured interference panel, including the
   statistical mixture control and active/inactive-block outcomes. This tests
   the fast competitors beyond the Gaussian fading control.
2. Resolve WGAN adequacy with bounded development and inspect sampling-step
   sensitivity. Preserve development/test separation and report any remaining
   baseline limitations. Do not repeatedly tune Sinkhorn alone to obtain a win.
3. Freeze selected configurations using validation, then confirm with fresh
   generator seeds and paired receiver evaluation. Receiver-seed variation is
   not a substitute for generator-seed uncertainty.
4. Run bounded transmitter/constellation optimization and expected-loss gradient
   checks with Monte Carlo reference floors. Keep this separate from receiver
   transfer and avoid equating pointwise Jacobians with expected-loss gradients.
5. Use these results to freeze the cluster campaign and manuscript claims.
   Record failures and structural assumptions alongside successful cases.

The study should explain when and why methods are useful. More benchmark rows
or a favorable Sinkhorn ranking alone would not establish that contribution.
