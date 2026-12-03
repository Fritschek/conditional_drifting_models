# Phase structure and expected-loss gradients

This is a mathematical qualification for the proposed transmitter experiment,
not a claim that the learned phase models have faithful gradients. It applies
to the phase-invariant additive noise in our current OFDM simulator.

## Equal laws can have different sample derivatives

For one complex input x=a exp(i theta), a>0, consider two exact samplers:

```
Y_phys(theta)  = a exp(i theta) H + N
Y_phase(theta) = exp(i theta) (a H + N')
```

N and N' have the same circular law and are independent of H. They may be
conditioned on the shared interference state B, provided that each noise
component remains circular. The two samplers have the same law for every
theta. Holding their respective random inputs fixed gives

```
dY_phys/dtheta  = i a exp(i theta) H
dY_phase/dtheta = i Y_phase
```

At a chosen theta0, couple the samples by setting N'=exp(-i theta0)N and then
holding N' fixed while differentiating. Outputs agree at theta0, but the
sample derivatives differ by iN. Sample-Jacobian equality is therefore not a
necessary condition for an exact differentiable channel sampler.

For a real-valued loss L, use the ordinary real-coordinate inner product.
At that coupled point the loss-gradient difference is

`<grad L(Y), iN>`.

Conditional on H and B, the function `E[L(c+exp(i alpha)N) | H,B]` is constant
in alpha, where c=a exp(i theta0)H. If L is continuously differentiable and
its rotation derivative has an integrable dominating envelope near alpha=0,
differentiating the expectation proves

`E[<grad L(c+N), iN> | H,B] = 0`.

Thus both exact samplers have the same expected loss gradient although their
sample derivatives differ. Their gradient variances can differ; no universal
variance ordering follows. The argument extends coordinatewise when additive
noise is invariant under independent coordinate rotations, as in each mixture
component of the present OFDM law. It does not extend automatically to general
colored or improper additive noise. Phase coordinates are singular at a=0.

## Consequence for the next experiment

Compare Monte Carlo estimates of the expected receiver loss gradient at the
same bounded constellation/codebook, including independent analytic-versus-
analytic estimates and their uncertainty. Pointwise Jacobian disagreement is
an auxiliary coupling-dependent quantity, not a stand-alone rejection test.

The proof above concerns exact channel laws over a neighborhood of the input.
Matching distributions at finitely many anchors, small SWD, finite sampler
tests, or the phase wrapper alone do not guarantee gradient accuracy for a
learned model. The phase construction can still have amplitude-law errors,
derivative errors and finite-sampling variance. Fixed-QPSK receiver-transfer
experiments do not test transmitter gradients.

`tests/test_phase_gradient_identity.py` checks the coupled outputs/derivatives
and the zero-mean extra term for a smooth nonlinear loss with fixed seeded
Gaussian-mixture noise. This is a numerical check of the stated identity,
not a learned-model performance result or a novelty claim.
