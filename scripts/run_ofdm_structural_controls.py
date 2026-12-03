"""Bounded, observed-pair structural OFDM controls and paired receiver evaluation."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from conditional_drifting.application_channels import OFDMChannel
from conditional_drifting.ofdm_application import PilotReceiver
from conditional_drifting.baselines.fast_evaluation import save, sync, write_json
from conditional_drifting.baselines.official_sources import sha256, load_sources
from conditional_drifting.baselines.application_generators import FastConfig, FastTrainer, FastImplant
from conditional_drifting.sspa_update_screen import load_official
from conditional_drifting.sspa_trajectory import rng_state, restore_rng
from scripts.ofdm_structural_controls import SharedCovariance
from scripts.ofdm_measurements_v2 import paired_receivers, energy_structure
from scripts.ofdm_frequency_training import train_receiver
from scripts.run_fast_channel_comparison import ensure_manifest


@torch.no_grad()
def validation(model, x, y):
    return sum(-model.log_prob(a, b).sum().item() for a, b in zip(x.split(128), y.split(128)))/(len(x)*model.tones)


def fit(channel, mixture, settings, path, device, resume):
    model = SharedCovariance(mixture=mixture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    g = torch.Generator(device=device).manual_seed(19401)
    vg = torch.Generator(device=device).manual_seed(119401)
    vx = channel.inputs(settings['validation_outputs'], device, vg)
    vy = channel.sample(vx, generator=vg)
    identity = dict(settings=settings, channel=channel.description(), mixture=mixture)
    trace, update, seconds, validation_seconds = [], 0, 0., 0.
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Structural checkpoint identity mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        g.set_state(state['generator_rng'].cpu())
        restore_rng(state['rng'])
        update, seconds, validation_seconds = state['update'], state['seconds'], state['validation_seconds']
        trace, best, best_loss, best_update, init = [state[k] for k in ('trace', 'best', 'best_loss', 'best_update', 'init')]
    else:
        def observations():
            for offset in range(0, settings['initialization_outputs'], 1024):
                x = channel.inputs(min(1024, settings['initialization_outputs']-offset), device, g)
                yield x, channel.sample(x, generator=g)
        sync(device)
        start = time.perf_counter()
        init = model.initialize(observations())
        sync(device)
        seconds += time.perf_counter()-start
        before = time.perf_counter()
        best_loss = validation(model, vx, vy)
        validation_seconds += time.perf_counter()-before
        best, best_update = deepcopy(model.state_dict()), 0
        trace.append(dict(update=0, validation_nll_per_complex=best_loss, seconds=seconds))
    for i in range(update, settings['fit_updates']):
        sync(device)
        before = time.perf_counter()
        x = channel.inputs(settings['fit_batch'], device, g)
        y = channel.sample(x, generator=g)
        loss = -model.log_prob(x, y).mean()/model.tones
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        sync(device)
        seconds += time.perf_counter()-before
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite structural NLL')
        if (i+1) % settings['validate_every'] == 0 or i+1 == settings['fit_updates']:
            before = time.perf_counter()
            score = validation(model, vx, vy)
            validation_seconds += time.perf_counter()-before
            if score < best_loss:
                best_loss, best_update, best = score, i+1, deepcopy(model.state_dict())
            trace.append(dict(update=i+1, train_nll_per_complex=loss.item(),
                              validation_nll_per_complex=score, seconds=seconds))
            save(path, dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                update=i+1, trace=trace, seconds=seconds, validation_seconds=validation_seconds,
                best=best, best_loss=best_loss, best_update=best_update, init=init,
                generator_rng=g.get_state(), rng=rng_state()))
            print(f'[structural fit] mixture={mixture} update={i+1} validation={score:.6g}', flush=True)
    model.load_state_dict(best)
    model.eval().requires_grad_(False)
    return model, dict(description=model.description(), trace=trace, initialization=init,
        selected_update=best_update, selected_validation_nll=best_loss,
        training_outputs=settings['initialization_outputs']+settings['fit_updates']*settings['fit_batch'],
        validation_outputs=len(vx), seconds=seconds, validation_seconds=validation_seconds)


def verify_parent(folder):
    m, r = [json.loads((folder/name).read_text()) for name in ('manifest.json', 'results.json')]
    if sha256(folder/'manifest.json') != r['manifest_sha256']:
        raise ValueError('Parent manifest changed')
    for name, digest in m['sources']['files'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError(f'Parent source changed: {name}')
    for name, digest in r['checkpoint_hashes'].items():
        if sha256(folder/name) != digest:
            raise ValueError(f'Parent checkpoint changed: {name}')
    return m, r


def run(args):
    torch.set_num_threads(2)
    channel = OFDMChannel(activity=.1 if args.condition == 'interference' else 0.)
    s = dict(profile=args.profile, initialization_outputs=65536, validation_outputs=8192,
        fit_updates=2000, fit_batch=128, validate_every=250, receiver_updates=5000,
        receiver_batch=256, receiver_seeds=[409401, 409402, 409403],
        evaluation_seed=719401, evaluation_blocks=16384, energy_seed=619401,
        energy_anchors=16, energy_samples=1024, esnos=[0., 5., 10., 15., 20.])
    if args.profile == 'smoke':
        s.update(initialization_outputs=512, validation_outputs=64, fit_updates=2,
            fit_batch=16, validate_every=1, receiver_updates=2, receiver_batch=16,
            receiver_seeds=[409401], evaluation_blocks=64, energy_anchors=2,
            energy_samples=32, esnos=[10.])
    files = list((ROOT/'conditional_drifting').rglob('*.py'))
    files += [ROOT/'scripts'/p for p in ('run_ofdm_structural_controls.py', 'ofdm_structural_controls.py',
        'ofdm_measurements_v2.py', 'ofdm_frequency_training.py', 'run_ofdm_receiver_development.py',
        'run_fast_channel_comparison.py', 'run_local_gradient_fidelity.py', 'run_symbolic_awgn_benchmark.py')]
    files += [ROOT/'Journal_version/ofdm_structural_protocol_20261013.md']
    manifest = dict(settings=s, channel=channel.description(), sources={str(p.relative_to(ROOT)):sha256(p) for p in files},
        runtime=dict(device=args.device, torch=str(torch.__version__), cuda=torch.version.cuda,
                     hardware=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'CPU'),
        selection='minimum held-out observation NLL; no physical test BER checkpoint selection',
        scope='structural baseline, smaller parameter count, no hidden-state labels/PDP in fitting')
    parent = ROOT/f'results/ofdm_frequency_{args.condition}_9401'
    if args.profile != 'smoke':
        parent_manifest, parent_results = verify_parent(parent)
        if parent_manifest['channel'] != json.loads(json.dumps(channel.description())):
            raise ValueError('Parent physical law differs')
        manifest['parent_results_sha256'] = sha256(parent/'results.json')
    ensure_manifest(args.out_dir/'manifest.json', json.loads(json.dumps(manifest)), args.resume)
    result_path = args.out_dir/'results.json'
    if result_path.exists() and args.resume:
        r = json.loads(result_path.read_text())
        assert r['manifest_sha256'] == sha256(args.out_dir/'manifest.json')
        for name, digest in r['checkpoints'].items():
            assert sha256(args.out_dir/name) == digest, name
        print('[complete] verified structural results', flush=True)
        return
    samplers, fits, metrics = dict(analytic=channel.sample), {}, {}
    for name, mixture in ([('structural_gaussian', False), ('structural_mixture', True)]
                          if channel.activity else [('structural_gaussian', False)]):
        model, info = fit(channel, mixture, s, args.out_dir/name/'fit.pt', args.device, args.resume)
        truth = channel.frequency_covariance(args.device)
        info['evaluation_covariance_relative_error'] = ((model.covariance()-truth).norm()/truth.norm()).item()
        fits[name], samplers[name] = info, model
    for name, sampler in samplers.items():
        metrics[name] = energy_structure(channel, sampler, args.device, s['energy_seed'],
                                         s['energy_anchors'], s['energy_samples'])
    if args.profile != 'smoke':
        official = load_sources(ROOT/'results/official_fast_sources_20261012')
        wflow = load_official(ROOT/'results/official_sources_20261010/W-Flow')
        for family, steps in (('sinkhorn', 1), ('flow', 32)):
            state = torch.load(parent/family/'generator.pt', map_location='cpu', weights_only=False)['trainer']
            trainer = FastTrainer(FastConfig(**state['config']), args.device, official, channel, wflow)
            trainer.restore(state)
            metrics[f'parent_{family}_{steps}'] = energy_structure(channel, FastImplant(trainer, steps),
                args.device, s['energy_seed'], s['energy_anchors'], s['energy_samples'])
    receivers, receiver_costs = {}, {}
    for seed in s['receiver_seeds']:
        for name, sampler in samplers.items():
            key = f'{name}_seed{seed}'
            receiver, _, cost = train_receiver(channel, sampler, args.out_dir/key/'receiver.pt', args.device,
                seed, s['receiver_updates'], s['receiver_batch'], min(500, s['receiver_updates']), args.resume)
            receivers[key], receiver_costs[key] = receiver, cost
    curves = paired_receivers(channel, receivers, args.device, s['evaluation_seed'],
                              s['evaluation_blocks'], esnos=s['esnos'])
    conventional = []
    for snr in s['esnos']:
        conventional.extend(paired_receivers(channel, {'pilot_LMMSE':PilotReceiver(channel, snr, args.device)},
            args.device, s['evaluation_seed'], s['evaluation_blocks'], esnos=[snr]))
    write_json(result_path, dict(manifest_sha256=sha256(args.out_dir/'manifest.json'), fits=fits,
        energy=metrics, receiver_costs=receiver_costs, curves=curves, conventional=conventional,
        checkpoints={str(p.relative_to(args.out_dir)):sha256(p) for p in args.out_dir.rglob('*.pt')}))
    print(f'[complete] {result_path}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition', choices=('clean', 'interference'), required=True)
    p.add_argument('--profile', choices=('smoke', 'development'), default='development')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    run(p.parse_args())
