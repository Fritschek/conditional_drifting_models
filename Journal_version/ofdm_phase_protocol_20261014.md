# Phase-structured one/few-step development panel

Written before scientific execution. This follows the completed same-generator
WGAN-GP screen, whose tested schedules failed adequacy. It does not silently
replace those records or make a final family ranking.

## Models and data

Use the existing clean/intermittent-interference 64-tone OFDM law and mixed
training inputs unchanged. All new neural models use the phase construction
in `ofdm_phase_structure_20261014.md`, no hidden H/noise/activity training
labels. Train Sinkhorn, conditional flow matching, DDPM and an EDM teacher
with seed29411, target600k parameters, 10k updates, batch256, four distinct
anchor draws and K64 observed outputs per anchor. Each sees exactly the same
40k anchors and 2.56m observed-output stream. Representation and information
are shared; objectives, optimizer settings and inference algorithms differ.

Use the frozen FastConfig defaults: learning rate2e-4, EMA.999, final EMA
weights. Sinkhorn retains AdamW(.9,.95), weight decay.01, warmup5000, normalized
upstream W-Flow loss, R.05 and10 Sinkhorn iterations, gradient clipping2.
Flow/DDPM use Adam and the existing observed-output objectives, gradient
clipping1. EDM uses the
official log-normal noise sampler, Karras loss/preconditioning and clipping1.
Its sigma range is .002..80 with sigma_data=.5. No clipping to image range.
Models are trained for their declared budget, with no test-selected epochs.

Sampling grid: Sinkhorn1; flow4/8/16/32 Euler evaluations; DDIM5/10/20/50
with eta0; EDM teacher40 nonzero Karras noise levels plus zero, Heun with
zero churn, 79 denoiser evaluations. Official numerical routines remain pinned.
The teacher is an adequacy reference, not a claimed fast generator.

Include saved multiplicative Sinkhorn, structural Gaussian and interference
mixture weights with validated parent hashes. These remain separate architecture
and parametric controls. Physical-channel receiver training is the reference.

## Receiver evaluation and teacher gate

For every sampling endpoint, fit three fresh paired receivers with seeds
429431..429433, 5k updates, batch256, the existing frequency receiver, fixed
QPSK and nominal10dB. Validation uses seed959411, 8192 common physical blocks
at10dB. The EDM teacher must have mean validation BER no more than .02 above
the physical-trained reference before any scientific student distillation.
Write that decision before final test evaluation. A failed gate means
"teacher inadequate; student not run", not "consistency failed".

If the teacher passes, initialize raw/EMA/target student networks from its
final EMA, use seed39411 and10k additional distillation updates with the
existing official 40-scale distillation loss. Count teacher plus student
5.12m observed outputs, teacher calls and all fitting seconds. Evaluate the
student at1/2 evaluations using the same receiver protocol. Student results
have a larger fitting budget than the direct10k baselines and must be labeled
accordingly. This is a practical teacher-gated comparison, not matched compute.

Test seed969411, 16,384 physical blocks at Es/N0=0,5,10,15,20dB. All methods
share blocks; record BER/SER/BLER, active/inactive splits, paired block moments
and Monte Carlo uncertainties. Receiver-seed SD is not generator-seed SD.
Use separate energy seed869411,16 QPSK anchors,1024 samples with independent
analytic floors. Record synchronized batch1/256 sampling and input-backward
timings,20 repetitions after3 warmups. Save actual training update time,
excluding checkpoint writes and separately reported receiver fitting.

## Reproducibility and scope

Freeze local source/protocol, upstream revision and parent checkpoint hashes.
Save all training/optimizer/RNG state and receiver checkpoints every500
updates. The run can resume; a changed manifest is rejected. Test all family
paths and the teacher/student branch with CPU/CUDA smoke profiles before full
execution. Smoke forces the student branch only to exercise it; smoke values
must never be interpreted as performance evidence.

One generator seed per condition, three receiver seeds, no final hyperparameter
or model-family ranking. If any baseline is inadequate, retain the result and
declare a separate bounded follow-up. Do not fix a failing method in place or
quietly select a favorable test endpoint. No full HPC campaign is launched by
this local development protocol.
