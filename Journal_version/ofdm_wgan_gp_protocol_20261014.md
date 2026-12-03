# Structure-matched WGAN-GP development comparison

Written before scientific execution. This implements the first panel in the
[fast comparison plan](ofdm_fast_comparison_plan_20261014.md). It does not
complete the modern few-step comparison or establish a final model ranking.
Frozen sources/results from earlier studies remain unchanged.

## Training

Use exactly the existing multiplicative Sinkhorn generator: two independent
128-real latent vectors, two learned 128-real-output SiLU MLPs, complex
coordinatewise Y=X*H(Z_h)+N(Z_n). Target generator capacity 600k (actual
600,912). Reuse generator initialization seed 19411 and the existing Sinkhorn
checkpoints at 10k; record their source/result/checkpoint hashes. The neural
WGAN receives no hidden fading/noise labels, true covariance or noise variance.

The conditional critic concatenates (y,x), with two LeakyReLU(.2) hidden
layers and a scalar output, targeting 600k parameters. No batch normalization
or weight clipping. Minimize E[D(fake,x)]-E[D(real,x)] + 10*GP; minimize
-E[D(fake,x)] for the generator. GP uses the norm of the derivative with
respect to y only, along real/fake interpolants at the same x. Reuse the
existing tested `baselines/gan.py::_gradient_penalty` implementation unchanged.
This is a local conditional PyTorch implementation of the published WGAN-GP
objective, not a claim to execute the original TensorFlow trainer verbatim.

Primary source: [Gulrajani et al. author implementation](https://github.com/igul222/improved_wgan_training),
with the conditional application adapted locally. Adam lr1e-4, betas(0,.9)
for both networks, no weight decay or warmup. Generator gradient clip2;
critic gradients checked for finiteness without clipping. These are bounded
development settings, not a certified best WGAN operating point.

Two schedules: one or five critic updates per generator update. Each executes
10,000 critic minibatches of 256 observed outputs, grouped as four anchors
with 64 independent channel samples each. Thus both see 2.56m observations
and 40k input anchors, the same input/output query stream as the matching
Sinkhorn run. Generator updates are 10k or 2k respectively. Each generator
update reuses the current critic minibatch's x with fresh latent noise, without
new physical queries. Record generator anchor visits (40k or 8k) separately.
The comparison matches observed data, not optimizer counts or total compute.

Both raw and EMA(.999 per generator update) endpoints are retained. This
avoids relying only on a slow EMA after the 2k-update schedule. All four
schedule/weight combinations receive downstream evaluation, not just a winner.
Save actual cumulative update time, critic gap/penalty, gradient norms and
oracle/generated counts at 500-critic-update checkpoints. Full optimizer,
global/condition/physical RNG state is resumable, including mid-cycle resumes.

## Evaluation and selection

Run both frozen clean and intermittent-interference OFDM conditions. Include
the previous multiplicative Sinkhorn final EMA, physical training, and the
previous fitted structural Gaussian (plus mixture under interference).
Previously fitted control weights remain unchanged, but all receivers are
retrained with three paired seeds409431--409433, 5k updates, batch256.

Validation is independent physical seed939411, 8192 blocks at10dB. Select
the WGAN schedule/weight endpoint with minimum mean validation BER across
the three receiver initializations. Fixed tie order: critic1/raw, critic1/EMA,
critic5/raw, critic5/EMA. Save selection before independent testing. A gap
above physical-trained validation BER of .02 fails the preliminary adequacy
gate. This selection is specific to receiver utility, not universal channel
fidelity. All test endpoints remain visible. Final confirmation requires
unused generator seeds and a frozen setting; this is not that confirmation.

Test seed949411, 16,384 common physical blocks per Es/N0 of0,5,10,15,20dB.
Export BER/SER/BLER, activity splits, paired block moments/Monte Carlo SEs.
The fixed receivers are trained at nominal10dB, not retrained along the curve.
Separately evaluate conditional SWD, energy and invariance using seed849411,
16 anchors,1024 samples each with independent physical floors. Receiver-seed
SD and conditional Monte Carlo uncertainty do not measure generator-seed spread.

Synchronize GPU timing with three warmups and20 recorded repetitions at
batch1 and256, for sampling and sampling-plus-input-backward. Reuse the
existing timing helper's Gaussian input vectors as runtime probes, not channel
accuracy samples. Count random sampling and model execution; exclude host
input construction. The neural samplers share the same architecture and
number of heads. Report fitting costs separately, including critic work.

## Verification and scope

Before training: CPU/CUDA tests of analytic linear-critic GP, fixed-condition
penalty, critic/generator update counts and gradient isolation, exact shared
generator initialization/query streams, and mid-critic-cycle resume. Smoke
and completed resume pipelines run in separate directories. Freeze source,
protocol and parent checkpoint hashes. Export compact records, not tensors.

This panel isolates a useful same-generator training comparison while retaining
optimizer differences appropriate to the two methods. Generic flow/consistency
checkpoints do not yet have comparable structure. Their saved-sampler checks
and structural adaptation remain separate, explicit work; do not claim they
were completed here or that this WGAN screen settles one/few-step competitiveness.
