"""Bounded same-generator WGAN-GP comparison against saved Sinkhorn models."""

import argparse
from dataclasses import asdict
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
from conditional_drifting.baselines.fast_evaluation import save, sync, write_json, timings
from conditional_drifting.baselines.official_sources import sha256
from scripts.ofdm_architecture_screen import MultiplicativeGenerator
from scripts.ofdm_wgan_gp import GPConfig, GPTrainer, DirectImplant
from scripts.ofdm_structural_controls import SharedCovariance
from scripts.ofdm_frequency_training import train_receiver
from scripts.ofdm_measurements_v2 import paired_receivers, energy_structure
from scripts.run_fast_channel_comparison import ensure_manifest


def fit(trainer, path, identity, resume, save_every=500):
    history = []
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('GP checkpoint identity mismatch')
        trainer.restore(state['trainer'])
        history = state['history']
    if trainer.update > trainer.cfg.updates:
        raise ValueError('Checkpoint exceeds budget')
    while trainer.update < trainer.cfg.updates:
        sync(trainer.device)
        before = time.perf_counter()
        row = trainer.step()
        sync(trainer.device)
        trainer.train_seconds += time.perf_counter()-before
        if trainer.update % 100 == 0 or trainer.update == trainer.cfg.updates:
            history.append(dict(row, seconds=trainer.train_seconds))
        if trainer.update % save_every == 0 or trainer.update == trainer.cfg.updates:
            save(path, dict(identity=identity, trainer=trainer.state(), history=history))
            print(f'[WGAN-GP] {path.parent.name} update={trainer.update} gap={row["critic_gap"]:.4g} '
                  f'penalty={row["penalty"]:.4g}', flush=True)
    return dict(config=asdict(trainer.cfg), counts=dict(trainer.counts), seconds=trainer.train_seconds,
        parameters=sum(p.numel() for p in trainer.model.parameters()),
        critic_parameters=sum(p.numel() for p in trainer.critic.parameters()), history=history)


def parent_records(condition, channel):
    folder = ROOT/f'results/ofdm_architecture_{condition}_20261013'
    m, r = [json.loads((folder/name).read_text()) for name in ('manifest.json','results.json')]
    if r['manifest_sha256'] != sha256(folder/'manifest.json') or m['channel'] != json.loads(json.dumps(channel.description())):
        raise ValueError('Architecture parent identity changed')
    for name, digest in m['sources'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError(f'Architecture source changed: {name}')
    path = folder/'multiplicative256_fresh/generator.pt'
    if sha256(path) != r['checkpoints']['multiplicative256_fresh/generator.pt']:
        raise ValueError('Sinkhorn parent checkpoint changed')
    records = dict(sinkhorn=dict(path=str(path.relative_to(ROOT)), sha256=sha256(path),
        training=r['generators']['multiplicative256_fresh']), **m['structural'])
    for name, value in records.items():
        if sha256(ROOT/value['path']) != value['sha256']:
            raise ValueError(f'Parent changed: {name}')
    return records


def run(args):
    torch.set_num_threads(2)
    channel = OFDMChannel(activity=.1 if args.condition == 'interference' else 0.)
    s = dict(profile=args.profile, seed=19411, updates=10000, batch=256, parameters=600000,
        critic_parameters=600000, critic_steps=[1,5], receiver_seeds=[409431,409432,409433],
        receiver_updates=5000, receiver_batch=256, validation_seed=939411, validation_blocks=8192,
        test_seed=949411, test_blocks=16384, esnos=[0.,5.,10.,15.,20.],
        energy_seed=849411, anchors=16, samples=1024, timing_repeats=20)
    if args.profile == 'smoke':
        s.update(updates=10,batch=128,parameters=60000,critic_parameters=60000,
            receiver_seeds=[409431],receiver_updates=2,receiver_batch=16,
            validation_blocks=64,test_blocks=64,esnos=[10.],anchors=2,samples=32,timing_repeats=2)
    parents = parent_records(args.condition,channel) if args.profile != 'smoke' else {}
    files = list((ROOT/'conditional_drifting').rglob('*.py'))
    files += [ROOT/'scripts'/name for name in ('ofdm_wgan_gp.py','run_ofdm_wgan_gp.py',
        'ofdm_architecture_screen.py','ofdm_structural_controls.py','ofdm_measurements_v2.py',
        'ofdm_frequency_training.py','run_ofdm_receiver_development.py','run_fast_channel_comparison.py',
        'run_local_gradient_fidelity.py','run_symbolic_awgn_benchmark.py')]
    files += [ROOT/'Journal_version/ofdm_wgan_gp_protocol_20261014.md']
    manifest = dict(settings=s, channel=channel.description(), parents=parents,
        sources={str(p.relative_to(ROOT)):sha256(p) for p in files},
        runtime=dict(device=args.device,torch=str(torch.__version__),cuda=torch.version.cuda,
                     hardware=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'CPU'),
        selection='minimum mean validation receiver BER over final GP schedule/raw/EMA endpoints; all test rows retained')
    ensure_manifest(args.out_dir/'manifest.json', json.loads(json.dumps(manifest)), args.resume)
    identity = sha256(args.out_dir/'manifest.json')
    result_path = args.out_dir/'results.json'
    if result_path.exists() and args.resume:
        result = json.loads(result_path.read_text())
        if result['manifest_sha256'] != identity:
            raise ValueError('Result manifest changed')
        for name, digest in result['checkpoints'].items():
            if sha256(args.out_dir/name) != digest:
                raise ValueError(f'Checkpoint changed: {name}')
        if sha256(args.out_dir/'selection.json') != result['selection_sha256']:
            raise ValueError('Selection record changed')
        print('[complete] verified WGAN-GP results',flush=True)
        return
    samplers, costs = dict(analytic=channel.sample), {}
    for steps in s['critic_steps']:
        cfg = GPConfig(seed=s['seed'],parameters=s['parameters'],critic_parameters=s['critic_parameters'],
                       critic_steps=steps,updates=s['updates'],batch=s['batch'])
        trainer = GPTrainer(cfg,channel,args.device)
        name = f'critic{steps}'
        costs[name] = fit(trainer,args.out_dir/name/'generator.pt',dict(manifest=identity,arm=name),args.resume)
        samplers[f'{name}_raw'] = DirectImplant(trainer.model)
        samplers[f'{name}_ema'] = DirectImplant(trainer.ema)
    for name, record in parents.items():
        state = torch.load(ROOT/record['path'],map_location='cpu',weights_only=False)
        if name == 'sinkhorn':
            model = MultiplicativeGenerator(channel.n,state['trainer']['config']['parameters']).to(args.device)
            model.load_state_dict(state['trainer']['ema'])
            samplers[name] = DirectImplant(model)
        else:
            if state['identity']['channel'] != channel.description():
                raise ValueError('Structural physical law changed')
            model = SharedCovariance(mixture=name=='structural_mixture').to(args.device)
            model.load_state_dict(state['best'])
            samplers[name] = model.eval().requires_grad_(False)
    energy = {name:energy_structure(channel,sampler,args.device,s['energy_seed'],s['anchors'],s['samples'])
              for name,sampler in samplers.items()}
    latency = {name:timings(sampler,channel.n,args.device,s['energy_seed']+1,[1,256],s['timing_repeats'])
               for name,sampler in samplers.items()}
    receivers, receiver_costs = {}, {}
    for seed in s['receiver_seeds']:
        for name,sampler in samplers.items():
            key = f'{name}_seed{seed}'
            receiver,_,cost = train_receiver(channel,sampler,args.out_dir/key/'receiver.pt',args.device,
                seed,s['receiver_updates'],s['receiver_batch'],500,args.resume)
            receivers[key],receiver_costs[key] = receiver,cost
    val = paired_receivers(channel,receivers,args.device,s['validation_seed'],s['validation_blocks'],esnos=[10.])
    scores = {name:sum(val[0]['rows'][f'{name}_seed{seed}']['all']['ber'] for seed in s['receiver_seeds'])/len(s['receiver_seeds'])
              for name in samplers}
    candidates = [f'critic{steps}_{weights}' for steps in s['critic_steps'] for weights in ('raw','ema')]
    selected = min(candidates,key=scores.get)
    selection = dict(manifest_sha256=identity,selected=selected,validation_means=scores,
                     adequate=scores[selected]-scores['analytic'] <= .02)
    selection_path = args.out_dir/'selection.json'
    if selection_path.exists():
        if not args.resume or json.loads(selection_path.read_text()) != selection:
            raise ValueError('Selection record differs on resume')
    else:
        write_json(selection_path,selection)
    curves = paired_receivers(channel,receivers,args.device,s['test_seed'],s['test_blocks'],esnos=s['esnos'])
    write_json(result_path,dict(manifest_sha256=identity,generators=costs,energy=energy,timings=latency,
        receiver_costs=receiver_costs,validation=val,selection=selection,selection_sha256=sha256(selection_path),
        curves=curves,checkpoints={str(p.relative_to(args.out_dir)):sha256(p) for p in args.out_dir.rglob('*.pt')}))
    print(f'[complete] {result_path}',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition',choices=('clean','interference'),required=True)
    p.add_argument('--profile',choices=('smoke','development'),default='development')
    p.add_argument('--device',default='cuda')
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())
