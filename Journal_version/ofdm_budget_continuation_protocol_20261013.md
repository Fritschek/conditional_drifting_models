# Bounded OFDM generator continuation

Child of the completed seed-9401 clean/interference pilots. Inspect the observed-
pair structural controls before launching this study. Preserve all original
manifests, checkpoints and 10k outcomes. No cluster submission is part of it.

Continue only Sinkhorn and Flow from their actual 10k optimizer/EMA/RNG states
to 20k and 40k. Batch 256, Sinkhorn K64 and Flow-32 are unchanged. Their update
equations do not use the configured stopping budget numerically: Flow's
progress variable is unused, and Sinkhorn has completed its absolute-update
5k warmup. Keep the original config intact; the child manifest owns the new
stopping bound. Reject other families. Save exact endpoints and resumable child
states; do not alter parent identities or restart training.

Count total and incremental seconds, oracle outputs and input anchors.
At 10k/20k/40k, Sinkhorn has 40k/80k/160k anchors and Flow has
2.56m/5.12m/10.24m. Each sees 2.56m/5.12m/10.24m oracle outputs. Thus this is
an output-budget trajectory, not an equal-input-diversity experiment.

At all three endpoints train the unchanged frequency receiver for 5k updates,
batch 256, using paired seeds 409411--409413 and the same label streams. Train
three physical references using the same seeds. These are development receiver
replicas for one generator trajectory, not three generator seeds.

Before physical test evaluation, select the earliest endpoint satisfying both:

- Mean validation BER at 10 dB is at most 0.02 above the physical-trained mean.
- Absolute 90th/99th energy-tail exceedance differences from independent physical
  samples are at most 0.02/0.005.

If none pass, select none. These tolerances screen practical adequacy, not
statistical equivalence. Validation uses 8192 physical blocks, seed 819401,
and 16 fixed QPSK anchors with 1024 samples, seed 819501. Every method uses the
same panels. Record per-anchor and pooled energy/marginal/covariance-related
measurements through the versioned measurement helper. Its invariance scores
and SWD are descriptive; they are not additional tuned selection criteria.

The independent test uses seed 919401, 16,384 blocks at Es/N0 0/5/10/15/20 dB.
Retain all endpoints irrespective of selection. Save pairwise block-loss sums
and squared sums for conditional Monte Carlo SEs. Report receiver-seed spread
separately. If 40k remains inadequate, prioritize conditional architecture or
anchor diversity, rather than automatic replication of the same setup.
