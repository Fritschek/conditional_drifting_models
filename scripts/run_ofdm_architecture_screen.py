"""Matched-budget OFDM architecture and input-anchor reuse screen."""

import argparse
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
from conditional_drifting.baselines.application_generators import FastConfig, FastImplant
from conditional_drifting.baselines.fast_evaluation import save, sync, write_json
from conditional_drifting.baselines.official_sources import load_sources, sha256
from conditional_drifting.sspa_update_screen import load_official
from scripts.ofdm_architecture_screen import ArchitectureTrainer
from scripts.ofdm_structural_controls import SharedCovariance
from scripts.ofdm_frequency_training import train_receiver
from scripts.ofdm_measurements_v2 import paired_receivers, energy_structure
from scripts.run_fast_channel_comparison import ensure_manifest

ARMS = [('generic128', 0), ('generic256', 0), ('multiplicative256', 0),
        ('generic256', 1024), ('multiplicative256', 1024)]


def train(trainer, path, identity, resume, save_every=500):
    trace = []
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Generator identity mismatch')
        trainer.restore(state['trainer'])
        trace = state['history']
    while trainer.update < trainer.cfg.updates:
        sync(trainer.device)
        before = time.perf_counter()
        row = trainer.step()
        sync(trainer.device)
        trainer.train_seconds += time.perf_counter()-before
        if trainer.update % 100 == 0 or trainer.update == trainer.cfg.updates:
            trace.append(dict(row, seconds=trainer.train_seconds))
        if trainer.update % save_every == 0 or trainer.update == trainer.cfg.updates:
            save(path, dict(identity=identity, trainer=trainer.state(), history=trace))
            print(f'[architecture] {path.parent.name} update={trainer.update} loss={row["loss"]:.6g}', flush=True)
    return dict(update=trainer.update, counts=dict(trainer.counts), seconds=trainer.train_seconds,
        parameters=sum(p.numel() for p in trainer.model.parameters()), latent_dim=trainer.latent_dim,
        distinct_anchor_draws=min(trainer.counts['input_anchors'], trainer.channel.bank_size)
            if trainer.channel.bank_size else trainer.counts['input_anchors'],
        anchor_bank_sha256=trainer.channel.bank_hash, history=trace)


def run(args):
    torch.set_num_threads(2)
    channel = OFDMChannel(activity=.1 if args.condition == 'interference' else 0.)
    s = dict(profile=args.profile, seed=19411, updates=10000, batch=256, parameters=600000,
        receiver_updates=5000, receiver_batch=256, receiver_seeds=[409421,409422,409423],
        test_seed=929411, test_blocks=16384, esnos=[0.,5.,10.,15.,20.],
        energy_seed=829411, anchors=16, samples=1024)
    if args.profile == 'smoke':
        s.update(updates=2, parameters=60000, receiver_updates=2, receiver_batch=16,
                 receiver_seeds=[409421], test_blocks=64, esnos=[10.], anchors=2, samples=32)
    official = load_sources(ROOT/'results/official_fast_sources_20261012')
    wflow = load_official(ROOT/'results/official_sources_20261010/W-Flow')
    structural = {}
    if args.profile != 'smoke':
        folder = ROOT/f'results/ofdm_structural_{args.condition}_20261013'
        prior = json.loads((folder/'results.json').read_text())
        if prior['manifest_sha256'] != sha256(folder/'manifest.json'):
            raise ValueError('Structural parent manifest mismatch')
        for name in ['structural_gaussian']+(['structural_mixture'] if channel.activity else []):
            path = folder/name/'fit.pt'
            if sha256(path) != prior['checkpoints'][f'{name}/fit.pt']:
                raise ValueError('Structural parent checkpoint mismatch')
            state = torch.load(path, map_location='cpu', weights_only=False)
            if state['identity']['channel'] != channel.description():
                raise ValueError('Structural physical law mismatch')
            structural[name] = dict(path=str(path.relative_to(ROOT)), sha256=sha256(path))
    files = list((ROOT/'conditional_drifting').rglob('*.py'))
    files += [ROOT/'scripts'/name for name in ('ofdm_architecture_screen.py','run_ofdm_architecture_screen.py',
        'ofdm_frequency_training.py','ofdm_measurements_v2.py','ofdm_structural_controls.py',
        'run_ofdm_receiver_development.py','run_fast_channel_comparison.py',
        'run_local_gradient_fidelity.py','run_symbolic_awgn_benchmark.py')]
    files += [ROOT/'Journal_version/ofdm_architecture_protocol_20261013.md']
    manifest = dict(settings=s, arms=ARMS, channel=channel.description(), structural=structural,
        sources={str(p.relative_to(ROOT)):sha256(p) for p in files}, official=official.records,
        wflow_sha256=sha256(ROOT/'results/official_sources_20261010/W-Flow/drift_loss_ot.py'),
        runtime=dict(device=args.device, torch=str(torch.__version__), cuda=torch.version.cuda,
                     hardware=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'CPU'),
        selection='fixed final EMA; all arms reported; no downstream selection')
    ensure_manifest(args.out_dir/'manifest.json', json.loads(json.dumps(manifest)), args.resume)
    manifest_sha = sha256(args.out_dir/'manifest.json')
    result_path = args.out_dir/'results.json'
    if args.resume and result_path.exists():
        r = json.loads(result_path.read_text())
        if r['manifest_sha256'] != manifest_sha:
            raise ValueError('Result identity mismatch')
        for name, digest in r['checkpoints'].items():
            if sha256(args.out_dir/name) != digest:
                raise ValueError(f'Checkpoint changed: {name}')
        print('[complete] verified architecture results', flush=True)
        return
    samplers, costs = dict(analytic=channel.sample), {}
    cfg = FastConfig(channel='OFDM', family='sinkhorn', seed=s['seed'], parameters=s['parameters'],
                     batch_size=s['batch'], updates=s['updates'])
    for architecture, bank in ARMS:
        name = architecture+('_fresh' if not bank else f'_bank{bank}')
        trainer = ArchitectureTrainer(cfg, args.device, official, channel, wflow, architecture, bank)
        costs[name] = train(trainer, args.out_dir/name/'generator.pt',
                            dict(manifest=manifest_sha, arm=name), args.resume)
        samplers[name] = FastImplant(trainer)
    for name, source in structural.items():
        state = torch.load(ROOT/source['path'], map_location='cpu', weights_only=False)
        model = SharedCovariance(mixture=name == 'structural_mixture').to(args.device)
        model.load_state_dict(state['best'])
        samplers[name] = model.eval().requires_grad_(False)
    energy = {name:energy_structure(channel, sampler, args.device, s['energy_seed'], s['anchors'], s['samples'])
              for name, sampler in samplers.items()}
    receivers, receiver_costs = {}, {}
    for seed in s['receiver_seeds']:
        for name, sampler in samplers.items():
            key = f'{name}_seed{seed}'
            receiver, _, cost = train_receiver(channel, sampler, args.out_dir/key/'receiver.pt', args.device,
                seed, s['receiver_updates'], s['receiver_batch'], 500, args.resume)
            receivers[key], receiver_costs[key] = receiver, cost
    curves = paired_receivers(channel, receivers, args.device, s['test_seed'], s['test_blocks'], esnos=s['esnos'])
    write_json(result_path, dict(manifest_sha256=manifest_sha, generators=costs, energy=energy,
        receiver_costs=receiver_costs, curves=curves,
        checkpoints={str(p.relative_to(args.out_dir)):sha256(p) for p in args.out_dir.rglob('*.pt')}))
    print(f'[complete] {result_path}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition', choices=('clean','interference'), required=True)
    p.add_argument('--profile', choices=('smoke','development'), default='development')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    run(p.parse_args())
