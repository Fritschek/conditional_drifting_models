# Fast wireless generator comparison

## Agreed framing

Study one-shot learned wireless channel simulation using Sinkhorn drifting.
Do not claim novelty for conditioning, multiplicative channel structure or
physics-informed generative modeling. The completed architecture intervention
shows a useful application result, not superiority of Sinkhorn over training
methods given comparable structural information.

This is a comparison design, not a frozen execution protocol. The first panel
has a separate [WGAN-GP protocol](ofdm_wgan_gp_protocol_20261014.md) and
[results](ofdm_gp_results_20261014.md). Read the
[completed architecture results](ofdm_architecture_results_20261014.md) for
its motivation. The modern few-step panel remains pending.

## Comparison panel

| Method | Proposed sampling evaluations | Purpose |
|---|---|---|
| Sinkhorn drifting | One direct generator call | Proposed training approach |
| WGAN-GP | One direct generator call | Same multiplicative generator, adversarial training |
| Consistency distillation | One and two denoiser evaluations | Purpose-trained fast generative alternative |
| Conditional flow matching | 4, 8, 16, 32 velocity evaluations | Few-step accuracy/cost curve |
| DDIM | 5, 10, 20; 50 as a higher-cost reference | Reduced-step diffusion comparison |
| Fitted structural Gaussian/mixture | Direct sampling | Strong application-specific statistical controls |
| Physical channel | Direct physical sampling | Downstream training reference |

A one-evaluation Euler flow sample can be retained as a truncation check. It
must not be presented as equivalent to a distilled or reflow-trained one-step
model. Extra model families should be added only if they answer a distinct
comparison question. Count model evaluations and actual batch-1/batched time;
one call containing two generator heads is not assumed to cost the same as
one denoiser evaluation.

## Existing implementation and gaps

The frozen application adapter already uses verified official numerical
routines for flow matching, DDIM and consistency distillation. The pinned
revisions are recorded in
`conditional_drifting/baselines/official_sources.py`. Keep them fixed; no
dependency upgrade or image-pretrained weights are needed for the channel task.

- Flow currently uses the official conditional OT probability path and Euler
  integration. The original OFDM pilot used 32 evaluations.
- DDIM uses the pinned OpenAI guided-diffusion implementation. The original
  OFDM entry point exposes 20 evaluations, although the adapter supports other
  valid respacings.
- Consistency has counted EDM teacher fitting and student distillation. The
  adapter supports one/two-evaluation sampling; the OFDM pilot exposes one.
  Its current budget splits equally between teacher and student. This is an
  existing development choice, not evidence that the teacher is adequately
  trained. Validate teacher quality before judging the distilled student.
- The old WGAN adapter uses clipped weights and RMSprop. A separate tested
  WGAN-GP implementation now exists in `scripts/ofdm_wgan_gp.py`, with the
  same multiplicative generator as Sinkhorn. The bounded one/five-critic
  schedule comparison retains raw and EMA endpoints. Baseline adequacy must
  still be established; do not treat an inadequate screen as a final WGAN
  comparison. The old audited implementation remains unchanged.

The completed consistency and flow pilots use generic output-space networks.
They are not structure-matched to the multiplicative generator. A new
[shared phase-structure adapter](ofdm_phase_structure_20261014.md) is implemented
for Sinkhorn, flow, DDIM and consistency. It models de-rotated outputs given
input amplitudes and restores the known transmitted phase. This is exact
distributional symmetry for the current simulator, not a universal wireless
assumption. Tests cover its objectives, sampling, input gradients and resume;
no full-budget performance panel has yet run with that adapter.

## Two distinct comparisons

First isolate the training method using exactly the same multiplicative
generator for Sinkhorn and WGAN-GP. Match generator capacity, latent law,
input coverage and available observed channel samples. Count critic work,
oracle draws, optimizer steps and actual elapsed training time separately.
Use validation to establish a reasonable critic schedule without selecting
against the final physical test set.

Then compare practical one/few-step alternatives. Give methods comparable
physical information and an adequate development budget, and report any
remaining architectural differences. A conditional velocity/denoising network
cannot simply be replaced with two unconditional H/N heads: its supervised
targets are observed-output velocities/noise, not hidden channel states.
The new phase adapter supplies an observation-space formulation for testing
that comparison. It differs from the two-head multiplicative model; include
phase-structured Sinkhorn to separate that architecture change from the loss.
Do not train competitors on true H/N labels unavailable to
Sinkhorn, or silently use estimated latent factors as ground truth.

Until the adapted baselines pass performance/teacher-adequacy checks, generic
fast baselines remain context rather than a mechanism-only ranking against
structured Sinkhorn. Keep the generic-versus-structured ablation visible.
The consistency teacher has a separate, unclipped upstream Heun sampler.
Count 2L-1 denoiser evaluations for L nonzero noise levels and validate that
teacher before interpreting its distilled student's one/two-step performance.

## Evaluation and budget rules

Retain the frozen clean/interference OFDM physical law, mixed training-input
law, fixed pilot pattern and frequency receiver. Retain fitted Gaussian and
mixture controls even if they outperform the neural models.

Use both an observation-budget view and measured training-time/utility curves;
equal epochs or generator parameter counts alone do not match training cost.
Count teacher preparation, distillation, critic updates and auxiliary fitting.
Keep repeated-output count and distinct-anchor exposure explicit. The existing
K64 Sinkhorn clouds consume more outputs per anchor than ordinary flow/DDIM
updates; matching total outputs does not match distinct input exposure.

Test receiver transfer on common physical blocks, with BER/SER/BLER,
active/inactive splits, paired Monte Carlo errors and independent receiver
seeds. Supplement with conditional distribution metrics and analytic floors.
Keep receiver-seed variability separate from generator-seed variability.
No final ranking from the current one-generator-seed screen.

Measure inference with synchronized GPU timing at batch 1 and the downstream
training batch, with warmup and repeated measurements. Measure input backward
cost separately. Count full fitting costs instead of extrapolating short
timing runs. A separate bounded transmitter/constellation experiment is needed
to evaluate differentiable-channel utility.

Before confirmation seeds or HPC submission, freeze validation selection rules,
baseline adequacy checks, generator budgets, source hashes and a complete
sampling grid. Preserve all completed evidence and failed baselines.

## Primary implementation references

- [Official consistency models](https://github.com/openai/consistency_models)
  supplies consistency training/distillation and one/multistep sampling.
- [Official flow matching library](https://github.com/facebookresearch/flow_matching)
  supplies probability-path and flow-matching components.
- [Official DDIM repository](https://github.com/ermongroup/ddim) documents the
  sampler; our existing implementation comes from pinned
  [guided-diffusion](https://github.com/openai/guided-diffusion).
- [MIMO-GAN](https://arxiv.org/html/2203.08588) is relevant wireless prior art
  for learned channel responses composed with known signal propagation, and
  uses a gradient-penalized adversarial objective.
