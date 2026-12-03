# Observed-pair structural OFDM controls

Development child of the frozen OFDM seed-9401 pilots, following the independent
application assessment. Existing weights, sources and protocols are unchanged.
This protocol is fixed before development results are inspected.

## Fitting

Use the same OFDM64 mixed-QPSK/Gaussian input law, eight fixed pilots, physical
noise, block fading and interference settings. Fit a shared free square complex
factor L, with R=LL*, and zero mean. Positive observation noise makes the
conditional likelihood nonsingular even when R is semidefinite. The clean
control learns one variance. Under interference fit both this Gaussian control
and a mixture with two ordered noise variances and input-independent learned
mixing weights. These are small structural models, not parameter-padded neural
comparators. No true covariance, PDP, taps or activity labels enter fitting.

Initialize from 65,536 observed pairs using complex off-diagonal regression and
diagonal power regression on variable-amplitude tones. Estimate the common
noise intercept and project the estimated covariance onto the PSD cone. For
the mixture initialize weights to 0.8/0.2 and noise levels to 0.5/3 times the
estimated average noise. This is a declared initialization, not the true
activity supplied as training information. Fit 2000 Adam updates, batch 128,
learning rate 0.001, clip gradient norm at one. Training stream seed is 19401.
Count initialization and training observations separately from validation.

Select the initializer or a 250-update checkpoint by minimum NLL on 8192 fixed
held-out observed pairs, seed 119401. Both families use the same observations.
Record all validation values, fitting/initialization time and validation time.
No downstream test result selects a fit. Covariance truth is used only for
post-fit evaluation. Checkpoints retain optimizer, best model and RNG states.

## Receiver and evaluation

Keep the existing frequency receiver and 5000 updates, batch 256, Adam 0.001.
Use three fresh/paired receiver initializations, seeds 409401--409403, for
physical training and every structural control. Seed 409401 repeats the prior
initialization deliberately as a bridge; it is not a new independent replica
of the previous seed-9401 study. Test fixed QPSK, not a learned constellation.

Primary operating point: 10 dB Es/N0. Report all 0/5/10/15/20 dB points with
16,384 physical blocks each, independent test streams beginning at seed 719401.
Run every receiver on exactly the same blocks. Retain marginal block sums and
squared sums, plus pairwise bit-error-difference sums/squared sums by activity.
Report test Monte Carlo uncertainty separately from receiver-seed variability;
there is only one fitted structural model per condition/family.

A useful preliminary gate is mean receiver BER no more than 0.02 above the
physical-trained mean at 10 dB for the clean Gaussian and interference mixture.
This is a development tolerance, not a hypothesis test or final paper margin.
Retain failures. Conventional pilot LMMSE still receives true second-order
statistics and test SNR, unlike the trained receiver.

## Saved-model measurements

Evaluate existing final-EMA Sinkhorn and Flow-32 checkpoints without retraining.
Use 16 fixed QPSK anchors, 1024 samples each, seed 619401. Save pooled and
per-anchor energy means, variances and quantiles, exact exceedance counts at
physical 90th/99th-percentile thresholds, per-anchor SWD and independent
analytic floors. Also compare pilot marginals and QPSK de-rotated distributions
across anchors. Invariance scores are descriptive, not acceptance guarantees
or constraints on fixed-latent Jacobians. The same panel covers the controls.

The next generator-budget study requires a separate continuation protocol.
No 10k checkpoint identity is edited here. No cluster job, package installation
or automatic dependency upgrade is part of this run.
