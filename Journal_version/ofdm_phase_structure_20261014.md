# Shared phase structure for fast OFDM generators

This is a mathematical/implementation preparation note, not a performance
result or a frozen full-budget experiment. It provides a common structural
prior for the modern fast baselines in the
[comparison plan](ofdm_fast_comparison_plan_20261014.md).

## Observation-space construction

Write each input as x=a*phi, where a=abs(x) and abs(phi)=1. Define phi=1
when x=0. Our fixed simulator has Y=diag(x)H+N_B, with circular, coordinatewise
phase-invariant additive noise conditional on the shared interference state B.
Noise is independent of H and the transmitted block. Thus

`diag(conj(phi))*Y | X=x` has the law of `diag(a)*H + N_B`.

This is equality in distribution, not equality using the same noise sample.
H may have arbitrary cross-subcarrier correlation: it is not rotated after
canonicalizing Y. The same statement holds for the shared Bernoulli mixture,
since each noise component has the required phase invariance. No true H,
covariance, mixture weight or noise variance is required to form (a,conj(phi)*y)
from observed (x,y). Independent coordinate rotations of general colored or
improper additive noise need not preserve its law; this is not universal.

A direct generator can be written `G(x,z)=diag(phi)*g(a,z)`. For a flow
velocity or denoiser use

`F(s,t,x)=diag(phi)*f(diag(conj(phi))*s,t,a)`.

At fixed x, the rotation is orthogonal in real coordinates. Squared-error
targets and isotropic Gaussian corruptions transform consistently. The
existing observed-output flow/diffusion/consistency objectives therefore
remain usable, with no inferred or privileged latent H/N training targets.
Scalar EDM skip/input/output coefficients commute with this rotation.

The flow adapter uses the upstream linear `CondOTProbPath` with independent
Gaussian starts and observed endpoints. That class name concerns the path
conditioned on its endpoints; it does not mean that this experiment solves a
minibatch OT assignment. Wireless input conditioning is supplied separately
to the velocity network. No novelty is claimed for conditional flow matching.

For QPSK and fixed unit pilots, all amplitudes are one. The canonical model
then has one input-amplitude condition while jointly generating the complete
received block. Joint pilot/data dependence remains a modeling requirement;
the construction does not replace it with independent coordinates. For the
mixed training law, Gaussian-input amplitudes still vary across tones.

For unit-amplitude QPSK blocks, this also suggests an application-specific
single-observation experiment: pool de-rotated observations from distinct
transmitted blocks, since their canonical conditional law is the same. The
present panel deliberately retains the shared four-anchor/K64 query budget,
so it does not validate that alternative data protocol. Pooling is not exact
for arbitrary varying amplitudes, intercarrier mixing or noise laws that
break the assumed symmetry. This is a possible follow-up, not a demonstrated
solution for arbitrary measured-channel data.

This prior differs from the two-independent-head multiplicative generator.
It enforces the conditional phase symmetry but does not impose an explicit
independent decomposition into fading and additive noise. Compare all methods
with this common prior, and retain the multiplicative architecture as a
separate ablation rather than calling the architectures identical.

## Implementation and constraints

`scripts/ofdm_phase_models.py` wraps the frozen base networks with no added
parameters. Timed flow/denoising states are de-rotated before the base network;
the untimed direct generator's latent noise is not de-rotated. Raw/EMA/target
networks receive the same wrapper, retaining optimizer parameter references.

For a later tightly data-matched panel, `CloudQueries` exposes four anchors
and 64 observations per anchor to every family at batch256. Flow/diffusion
still use their ordinary per-observation objectives; only the batching policy
changes. Counters record true anchor draws, not the number of repeated rows.
Physical queries use a separate RNG and complete states are resumable.
This is a grouping choice to isolate information exposure, not necessarily
the optimal sampling allocation for every method. An ordinary fresh-input
baseline remains useful as a separate application-budget comparison.

Differentiability at zero-amplitude inputs is not a general guarantee. The
implementation returns finite values with phi=1 at zero, but derivatives near
zero can be ill-conditioned. Fixed-QPSK receiver training avoids this issue.
Any learned-constellation experiment needs an explicit domain/calibration test
before treating input gradients as physically faithful.

Six tests pass on CPU and CUDA. They cover direct/field equivariance,
conditional covariance transformation, zero-input behavior, gradients away
from zero, matching query streams/counters, all-family training/sampling,
teacher/student updates and exact checkpoint resume. Input-energy accounting
uses distinct anchor draws rather than repeated observation rows.
An additional teacher sampler extracts the verified upstream `sample_heun`
solver and `to_d` conversion unchanged. It uses EDM preconditioning, zero
churn and no image-range clipping. With L nonzero noise levels followed by
zero, it evaluates the denoiser 2L-1 times. The final step is Euler. A separate
test checks that count, phase equivariance, differentiable sampling and the
absence of image-range clipping. This allows a proper iterative teacher
adequacy check before evaluating its one/two-step distilled student.
These are implementation tests only. Teacher adequacy, full-budget few-step
performance and runtime are evaluated in the separately
[declared phase panel](ofdm_phase_protocol_20261014.md), whose scientific
execution has now started. They are not established by the tests themselves.
