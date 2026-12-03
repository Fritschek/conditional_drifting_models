"""Explicit child continuation of the frozen seed-9401 Sinkhorn/Flow OFDM pilots."""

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
from conditional_drifting.baselines.application_generators import FastConfig, FastTrainer, FastImplant
from conditional_drifting.baselines.official_sources import load_sources, sha256
from conditional_drifting.baselines.fast_evaluation import save, sync, write_json
from conditional_drifting.sspa_update_screen import load_official
from scripts.run_ofdm_structural_controls import verify_parent
from scripts.run_fast_channel_comparison import ensure_manifest
from scripts.ofdm_frequency_training import train_receiver
from scripts.ofdm_measurements_v2 import energy_structure, paired_receivers


def continue_training(trainer, parent, folder, targets, identity, resume, save_every=500):
    if trainer.cfg.family not in ('sinkhorn', 'flow'):
        raise ValueError('Only budget-independent Flow and warmed-up Sinkhorn schedules are supported')
    path = folder/'latest.pt'
    trace = list(parent['history'])
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        child = torch.load(path, map_location='cpu', weights_only=False)
        if child['identity'] != identity:
            raise ValueError('Child continuation identity mismatch')
        trainer.restore(child['trainer'])
        trace = child['history']
    else:
        trainer.restore(parent['trainer'])
    if targets[0] != parent['trainer']['update'] or trainer.update > targets[-1]:
        raise ValueError('Invalid continuation bounds')
    # Keep the original algorithm config byte-for-byte. The new stopping budget
    # is owned by this child manifest; neither supported update uses it numerically.
    if not (folder/f'update{targets[0]}.pt').exists():
        save(folder/f'update{targets[0]}.pt', dict(identity=identity, **parent))
    while trainer.update < targets[-1]:
        sync(trainer.device)
        start = time.perf_counter()
        row = trainer.step()
        sync(trainer.device)
        trainer.train_seconds += time.perf_counter()-start
        if trainer.update % 100 == 0 or trainer.update in targets:
            trace.append(dict(row, seconds=trainer.train_seconds))
        if trainer.update % save_every == 0 or trainer.update in targets:
            state = dict(identity=identity, trainer=trainer.state(), history=trace, kind='standard')
            save(path, state)
            if trainer.update in targets:
                save(folder/f'update{trainer.update}.pt', state)
            if trainer.update % 5000 == 0 or trainer.update in targets:
                print(f'[continuation] {trainer.cfg.family} update={trainer.update} loss={row["loss"]:.6g}', flush=True)
    for target in targets:
        if not (folder/f'update{target}.pt').exists():
            raise FileNotFoundError(f'Missing child endpoint {target}')


def run(args):
    torch.set_num_threads(2)
    channel = OFDMChannel(activity=.1 if args.condition == 'interference' else 0.)
    parent = ROOT/f'results/ofdm_frequency_{args.condition}_9401'
    pm, pr = verify_parent(parent)
    if pm['channel'] != json.loads(json.dumps(channel.description())):
        raise ValueError('Parent physical law differs')
    targets = [10000, 20000, 40000]
    s = dict(targets=targets, families=['sinkhorn', 'flow'], batch=256, receiver_updates=5000,
        receiver_batch=256, receiver_seeds=[409411,409412,409413],
        validation_seed=819401, validation_blocks=8192, energy_seed=819501,
        anchors=16, samples=1024, test_seed=919401, test_blocks=16384,
        esnos=[0.,5.,10.,15.,20.], primary_esno=10.)
    official = load_sources(ROOT/'results/official_fast_sources_20261012')
    wflow = load_official(ROOT/'results/official_sources_20261010/W-Flow')
    files = list((ROOT/'conditional_drifting').rglob('*.py'))
    files += [ROOT/'scripts'/name for name in ('run_ofdm_budget_continuation.py', 'ofdm_measurements_v2.py',
        'run_ofdm_structural_controls.py', 'ofdm_structural_controls.py', 'ofdm_frequency_training.py',
        'run_ofdm_receiver_development.py','run_fast_channel_comparison.py',
        'run_local_gradient_fidelity.py','run_symbolic_awgn_benchmark.py')]
    files += [ROOT/'Journal_version/ofdm_budget_continuation_protocol_20261013.md']
    manifest = dict(settings=s, channel=channel.description(), parent_manifest_sha256=sha256(parent/'manifest.json'),
        parent_results_sha256=sha256(parent/'results.json'), parent_checkpoints=pr['checkpoint_hashes'],
        sources={str(p.relative_to(ROOT)):sha256(p) for p in files}, official=official.records,
        wflow_sha256=sha256(ROOT/'results/official_sources_20261010/W-Flow/drift_loss_ot.py'),
        runtime=dict(device=args.device, torch=str(torch.__version__), cuda=torch.version.cuda),
        selection='earliest endpoint passing validation BER+energy tolerance; none if no endpoint passes')
    ensure_manifest(args.out_dir/'manifest.json', json.loads(json.dumps(manifest)), args.resume)
    manifest_sha = sha256(args.out_dir/'manifest.json')
    result_path = args.out_dir/'results.json'
    if args.resume and result_path.exists():
        r = json.loads(result_path.read_text())
        assert r['manifest_sha256'] == manifest_sha
        for name, digest in r['checkpoints'].items():
            assert sha256(args.out_dir/name) == digest, name
        print('[complete] verified continuation results', flush=True)
        return
    costs, samplers = {}, dict(analytic=channel.sample)
    for family in s['families']:
        state = torch.load(parent/family/'generator.pt', map_location='cpu', weights_only=False)
        cfg = FastConfig(**state['trainer']['config'])
        if cfg.batch_size != 256 or cfg.updates != 10000 or (family == 'sinkhorn' and cfg.samples_per_input != 64):
            raise ValueError('Unexpected parent configuration')
        trainer = FastTrainer(cfg, args.device, official, channel, wflow)
        identity = dict(manifest=manifest_sha, parent_checkpoint=sha256(parent/family/'generator.pt'), family=family)
        folder = args.out_dir/family
        continue_training(trainer, state, folder, targets, identity, args.resume)
        for target in targets:
            child = torch.load(folder/f'update{target}.pt', map_location='cpu', weights_only=False)
            trainer.restore(child['trainer'])
            name = f'{family}_update{target}'
            samplers[name] = FastImplant(trainer, 32 if family == 'flow' else 1)
            costs[name] = dict(update=target, counts=dict(trainer.counts), seconds=trainer.train_seconds,
                incremental_seconds=trainer.train_seconds-state['trainer']['train_seconds'],
                history=child['history'], parameters=sum(p.numel() for p in trainer.model.parameters()))
    energy = {name:energy_structure(channel, sampler, args.device, s['energy_seed'], s['anchors'], s['samples'])
              for name, sampler in samplers.items()}
    receivers, receiver_costs = {}, {}
    for seed in s['receiver_seeds']:
        for name, sampler in samplers.items():
            key = f'{name}_seed{seed}'
            receiver, _, cost = train_receiver(channel, sampler, args.out_dir/key/'receiver.pt', args.device,
                seed, s['receiver_updates'], s['receiver_batch'], 500, args.resume)
            receivers[key], receiver_costs[key] = receiver, cost
    val = paired_receivers(channel, receivers, args.device, s['validation_seed'], s['validation_blocks'], esnos=[10.])
    rows = val[0]['rows']
    ref = sum(rows[f'analytic_seed{seed}']['all']['ber'] for seed in s['receiver_seeds'])/len(s['receiver_seeds'])
    selection, checks = {}, {}
    for family in s['families']:
        selection[family] = None
        for target in targets:
            name = f'{family}_update{target}'
            ber = sum(rows[f'{name}_seed{seed}']['all']['ber'] for seed in s['receiver_seeds'])/len(s['receiver_seeds'])
            e = energy[name]
            delta = [abs(a/e['learned']['pooled']['count']-b/e['analytic_floor']['pooled']['count'])
                     for a,b in zip(e['learned']['pooled']['exceedance_counts'], e['analytic_floor']['pooled']['exceedance_counts'])]
            passed = ber-ref <= .02 and delta[0] <= .02 and delta[1] <= .005
            checks[name] = dict(validation_ber=ber, reference_ber=ref, tail_probability_errors=delta, passed=passed)
            if passed and selection[family] is None:
                selection[family] = target
    write_json(args.out_dir/'selection.json', dict(manifest_sha256=manifest_sha, checks=checks, selected=selection))
    curves = paired_receivers(channel, receivers, args.device, s['test_seed'], s['test_blocks'], esnos=s['esnos'])
    write_json(result_path, dict(manifest_sha256=manifest_sha, generators=costs, energy=energy,
        receiver_costs=receiver_costs, validation=val, selection=selection, selection_checks=checks, curves=curves,
        checkpoints={str(p.relative_to(args.out_dir)):sha256(p) for p in args.out_dir.rglob('*.pt')}))
    print(f'[complete] {result_path}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition', choices=('clean','interference'), required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    run(p.parse_args())
