"""Paired physical block statistics and fixed-QPSK energy/structure measurements."""

import itertools
import math

import torch

from conditional_drifting.application_channels import as_complex, as_real
from conditional_drifting.sspa_trajectory import isolated_rng
from conditional_drifting.metrics import conditional_anchor_swd


def group_summary(bits, symbols, mask, data_tones):
    b, s = bits[mask].double(), symbols[mask]
    n = len(b)
    total, squares = b.sum().item(), b.square().sum().item()
    return dict(blocks=n, bit_errors=int(total), symbol_errors=int(s.sum()),
                block_errors=int((s > 0).sum()), sum_squared_block_bit_errors=squares,
                ber=total/(n*2*data_tones) if n else None,
                ser=s.sum().item()/(n*data_tones) if n else None,
                bler=(s > 0).float().mean().item() if n else None,
                ber_mc_se=math.sqrt(max(0., squares-total*total/n)/(n*(n-1)))/(2*data_tones) if n > 1 else None)


@torch.no_grad()
def paired_receivers(channel, receivers, device, seed, blocks=16384, batch=512,
                     esnos=(0., 5., 10., 15., 20.)):
    curves = []
    for snr in esnos:
        labels_rng = torch.Generator(device=device).manual_seed(seed)
        channel_rng = torch.Generator(device=device).manual_seed(seed+1)
        bit_counts, symbol_counts, activities = {k: [] for k in receivers}, {k: [] for k in receivers}, []
        for offset in range(0, blocks, batch):
            labels = torch.randint(4, (min(batch, blocks-offset), len(channel.data_indices)),
                                   device=device, generator=labels_rng)
            y, state = channel.sample(channel.waveform(labels), esno_db=snr,
                                      generator=channel_rng, return_state=True)
            activities.append(state['activity'].cpu())
            for name, receiver in receivers.items():
                pred = receiver(y).argmax(-1)
                xor = pred ^ labels
                bit_counts[name].append(((xor & 1)+((xor >> 1) & 1)).sum(-1).cpu())
                symbol_counts[name].append((pred != labels).sum(-1).cpu())
        bits = {k: torch.cat(v) for k, v in bit_counts.items()}
        symbols = {k: torch.cat(v) for k, v in symbol_counts.items()}
        active = torch.cat(activities)
        masks = dict(all=torch.ones_like(active), active=active, inactive=~active)
        rows = {k: {g: group_summary(bits[k], symbols[k], mask, len(channel.data_indices))
                    for g, mask in masks.items()} for k in receivers}
        pairs = []
        for a, b in itertools.combinations(receivers, 2):
            groups = {}
            for g, mask in masks.items():
                diff = (bits[a][mask]-bits[b][mask]).double()
                n, total, squares = len(diff), diff.sum().item(), diff.square().sum().item()
                scale = 2*len(channel.data_indices)
                groups[g] = dict(blocks=n, sum_bit_error_difference=total,
                    sum_squared_bit_error_difference=squares,
                    ber_difference=total/(n*scale) if n else None,
                    paired_mc_se=math.sqrt(max(0., squares-total*total/n)/(n*(n-1)))/scale if n > 1 else None)
            pairs.append(dict(a=a, b=b, groups=groups))
        curves.append(dict(esno_db=snr, rows=rows, pairs=pairs,
                           stream=dict(seed=seed, batch=batch, blocks=blocks)))
    return curves


@torch.no_grad()
def energy_structure(channel, sampler, device, seed, anchors=16, samples=1024):
    with isolated_rng(seed):
        rng = torch.Generator(device=device).manual_seed(seed)
        labels = torch.randint(4, (anchors, len(channel.data_indices)), device=device, generator=rng)
        x = channel.waveform(labels)
        xx = x.repeat_interleave(samples, 0)
        truth, floor = [channel.sample(xx).reshape(anchors, samples, -1) for _ in range(2)]
        learned = torch.cat([sampler(chunk) for chunk in xx.split(512)]).reshape_as(truth)
        probs = truth.new_tensor([0., .01, .05, .1, .25, .5, .75, .9, .95, .99, .999, 1.])
        threshold = torch.quantile(as_complex(truth).abs().square().mean(-1).flatten(), truth.new_tensor([.9, .99]))
        pc = [2*i+j for i in channel.pilot_indices for j in (0, 1)]

        def stats(v):
            energies = as_complex(v).abs().square().mean(-1)
            def panel(e):
                return dict(count=e.numel(), mean=e.mean().item(), variance=e.var().item(),
                    quantiles=torch.quantile(e, probs).tolist(),
                    exceedance_counts=[int((e > t).sum()) for t in threshold])
            return dict(pooled=panel(energies.flatten()), per_anchor=[panel(e) for e in energies])

        def invariance(v):
            pilot = v[..., pc]
            rotated = as_real(as_complex(v)*as_complex(x)[:, None].conj())
            return dict(pilot_cross_anchor_swd=conditional_anchor_swd(pilot[1:], pilot[:1].expand_as(pilot[1:]),
                            num_projections=64, seed=seed+2),
                        derotated_cross_anchor_swd=conditional_anchor_swd(rotated[1:], rotated[:1].expand_as(rotated[1:]),
                            num_projections=64, seed=seed+3))
        return dict(anchors=anchors, samples=samples, seed=seed, quantile_probabilities=probs.tolist(),
                    energy_thresholds=threshold.tolist(), true=stats(truth), analytic_floor=stats(floor),
                    learned=stats(learned), invariance_learned=invariance(learned),
                    invariance_analytic=invariance(floor),
                    per_anchor_swd=[conditional_anchor_swd(truth[i:i+1], learned[i:i+1],
                        num_projections=64, seed=seed+4) for i in range(anchors)],
                    per_anchor_floor=[conditional_anchor_swd(truth[i:i+1], floor[i:i+1],
                        num_projections=64, seed=seed+4) for i in range(anchors)])
