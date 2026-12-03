# OFDM architecture and anchor-reuse screen

Written before the scientific runs. Earlier scripts, sources, checkpoints and
protocols remain frozen. This is a bounded local mechanism screen, not a final
multi-generator-seed comparison or a cluster submission.

## Question and contrasts

Can a multiplicative conditional architecture repair receiver utility at the
existing observation budget? Separately, how sensitive are the two architectures
to reusing a small set of input anchors?

Five arms in each of the existing clean and intermittent-interference OFDM laws:

| Arm | Architecture | Real latent dimension | Anchor regime |
|---|---|---:|---|
| generic128_fresh | Concatenated input/noise MLP | 128 | Fresh |
| generic256_fresh | Concatenated input/noise MLP | 256 | Fresh |
| multiplicative256_fresh | Two independent learned MLPs | 256 | Fresh |
| generic256_bank1024 | Concatenated input/noise MLP | 256 | Cyclic bank of 1024 |
| multiplicative256_bank1024 | Two independent learned MLPs | 256 | Cyclic bank of 1024 |

The multiplicative mapping is Y = X * H_theta(Z_h) + N_theta(Z_n), using complex
coordinatewise multiplication. Independent 128-real Gaussian latent vectors
feed two unrestricted 128-real-output MLPs. The two heads each target 300k
parameters; generic networks target 600k. Exact counts are exported. No true
PDP, covariance, thermal variance, activity labels or Gaussian/mixture law is
provided to these neural generators. Only observed (x,y) enter the Sinkhorn loss.
The multiplicative and additive-independent structure is a substantial prior.
It is appropriate for these constructed laws, not a universal channel model.
The noise head is not constrained to circularity or isotropy. Thus QPSK
de-rotation invariance is not guaranteed, although fixed-pilot marginal
invariance is structural. No sample-path Jacobian equivalence is claimed.

The primary architecture contrast uses the two 256-latent fresh arms. The
128-latent fresh control identifies changes caused by latent size. The bank
arms form a 2x2 architecture/reuse panel with the 256-latent fresh arms.
They use fresh physical output draws on every visit, not a fixed measured
dataset. Bank anchors are the first 1024 fresh anchors, drawn in batches of
four with the same RNG seed and then cycled. Fresh arms draw 40,000 anchors.
Both have 40,000 anchor visits and 2,560,000 observed outputs. This tests
restricted diversity; it does not test increasing diversity beyond the parent
recipe. At fixed K, increasing independent anchor draws requires more outputs
or a changed allocation. No such confounded contrast is claimed here.

## Fixed numerical settings

One generator seed 19411 per arm/condition, 10,000 updates, batch 256, K=64
generated/positive/reference, official normalized quadratic W-Flow loss,
10 Sinkhorn iterations, R=.05. AdamW (.9,.95), weight decay .01, learning rate
warmup 1e-6 to .0002 over 5000 updates, gradient clip 2, EMA .999.
Use final EMA only; no model selection or tuning against receiver BER.
Models use two hidden SiLU layers per MLP. Physical queries have an independent
RNG shared across arms; generator random draws are reset after initialization.
The two 256-latent architectures receive identical training input/output draws
within each anchor regime. Model initialization cannot be weight-matched across
different shapes. Timing includes update work, not checkpointing/evaluation.

Three receiver initializations 409421--409423, the frozen frequency ResNet,
5000 updates of batch 256, Adam .001. Fixed QPSK receiver-only training, no
transmitter gradient. Physical-trained and previous observed-pair structural
controls are retrained with these same receiver seeds. The structural weights
are loaded unchanged and identified by SHA256, not refitted or selected here.
Clean includes the structural Gaussian; interference includes Gaussian and
mixture. Comparisons to these controls are not capacity/observation matched.

Independent physical test: seed 929411, 16,384 blocks per Es/N0 in 0,5,10,15,20
dB, identical blocks across all receivers. Primary point 10 dB. Export BER,
SER, BLER, activity splits, paired block-error moments and Monte Carlo SEs.
Report receiver-seed SD separately from Monte Carlo error; there is only one
generator seed. Energy/conditional-SWD/invariance panel uses seed 829411,
16 fresh QPSK anchors, 1024 samples each, and independent physical floors.
Use all final arms even if they fail. A 0.02 absolute excess-BER threshold is
only a descriptive preliminary adequacy check, not checkpoint selection.

## Reproducibility and checks

New implementation is confined to versioned scripts. Freeze source/protocol,
pinned official-source and structural checkpoint hashes in each manifest.
Checkpoint all model/EMA/optimizer, condition RNG, physical RNG, global RNG,
bank cursor and cost counters. Resume rejects changed identities. CPU/CUDA
tests cover complex multiplication/input gradients, fixed-pilot dependence,
matched streams, budget counts, exact interrupted continuation and identity
rejection. End-to-end smoke runs use separate output directories and do not
provide scientific evidence. Export compact records without model weights.
