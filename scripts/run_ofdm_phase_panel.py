"""Phase-structured few-step OFDM comparison with an explicit teacher gate."""

import argparse
from dataclasses import asdict,replace
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch

from conditional_drifting.application_channels import OFDMChannel
from conditional_drifting.baselines.application_generators import FastConfig,FastImplant,parameter_count
from conditional_drifting.baselines.fast_evaluation import write_json,timings
from conditional_drifting.baselines.official_sources import load_sources,definitions,sha256
from conditional_drifting.sspa_update_screen import load_official,OFFICIAL_COMMIT
from scripts.application_local_common import train_stage
from scripts.ofdm_phase_models import PhaseTrainer,TeacherImplant,teacher_sampler
from scripts.ofdm_architecture_screen import MultiplicativeGenerator
from scripts.ofdm_wgan_gp import DirectImplant
from scripts.ofdm_structural_controls import SharedCovariance
from scripts.ofdm_frequency_training import train_receiver
from scripts.ofdm_measurements_v2 import paired_receivers,energy_structure
from scripts.run_ofdm_wgan_gp import parent_records
from scripts.run_fast_channel_comparison import ensure_manifest


def cost(trainer,path):
    return dict(config=asdict(trainer.cfg),counts=dict(trainer.counts),
        seconds=trainer.train_seconds,parameters=parameter_count(trainer.model),
        input_energy_sum=trainer.input_energy_sum,checkpoint_sha256=sha256(path))


def run(a):
    torch.set_num_threads(2)
    s=dict(profile=a.profile,seed=29411,updates=10000,batch=256,parameters=600000,
        receiver_seeds=[429431,429432,429433],receiver_updates=5000,receiver_batch=256,
        validation_seed=959411,validation_blocks=8192,test_seed=969411,test_blocks=16384,
        energy_seed=869411,anchors=16,samples=1024,timing_repeats=20,save_every=500,
        esnos=[0.,5.,10.,15.,20.],flow_steps=[4,8,16,32],ddim_steps=[5,10,20,50],teacher_levels=40)
    if a.profile=='smoke':
        s.update(updates=2,batch=128,parameters=60000,receiver_seeds=[429431],
            receiver_updates=2,receiver_batch=16,validation_blocks=64,test_blocks=64,
            anchors=2,samples=32,timing_repeats=2,save_every=1,esnos=[10.],
            flow_steps=[4],ddim_steps=[5],teacher_levels=4)
    channel=OFDMChannel(activity=.1 if a.condition=='interference' else 0.)
    official=load_sources(a.source_dir)
    wflow=load_official(a.wflow_source)
    heun=teacher_sampler(official,a.source_dir)
    ns=dict(vars(official.cm))
    definitions(a.source_dir/'consistency_models/cm/resample.py',('LogNormalSampler',),ns)
    sigma=ns['LogNormalSampler']()
    parents=parent_records(a.condition,channel) if a.profile!='smoke' else {}
    if parents:
        parents['multiplicative_sinkhorn']=parents.pop('sinkhorn')
    files=list((ROOT/'conditional_drifting').rglob('*.py'))
    files += [ROOT/'scripts'/name for name in (
        'run_ofdm_phase_panel.py','ofdm_phase_models.py','application_local_common.py',
        'ofdm_architecture_screen.py','ofdm_wgan_gp.py','run_ofdm_wgan_gp.py',
        'ofdm_structural_controls.py','ofdm_measurements_v2.py','ofdm_frequency_training.py',
        'run_ofdm_receiver_development.py','run_fast_channel_comparison.py',
        'run_local_gradient_fidelity.py','run_symbolic_awgn_benchmark.py')]
    files += [ROOT/'Journal_version/ofdm_phase_protocol_20261014.md']
    manifest=dict(settings=s,channel=channel.description(),parents=parents,
        sources={str(p.relative_to(ROOT)):sha256(p) for p in files},official=official.records,
        wflow=dict(commit=OFFICIAL_COMMIT,sha256=sha256(a.wflow_source/'drift_loss_ot.py')),
        runtime=dict(device=a.device,torch=str(torch.__version__),cuda=torch.version.cuda,
                     hardware=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU'))
    ensure_manifest(a.out_dir/'manifest.json',json.loads(json.dumps(manifest)),a.resume)
    identity=sha256(a.out_dir/'manifest.json')
    result_path=a.out_dir/'results.json'
    if result_path.exists() and a.resume:
        r=json.loads(result_path.read_text())
        if r['manifest_sha256']!=identity or r['gate_sha256']!=sha256(a.out_dir/'teacher_gate.json'):
            raise ValueError('Completed result identity changed')
        for name,digest in r['checkpoints'].items():
            if sha256(a.out_dir/name)!=digest:
                raise ValueError(f'Checkpoint changed: {name}')
        print('[complete] verified phase panel',flush=True)
        return
    samplers,costs,nfe=dict(analytic=channel.sample),{},dict(analytic=None)
    for name,family in [('sinkhorn','sinkhorn'),('flow','flow'),('diffusion','diffusion'),('teacher','consistency')]:
        cfg=FastConfig(channel=channel.version,family=family,seed=s['seed'],parameters=s['parameters'],
                       updates=s['updates'],batch_size=s['batch'])
        trainer=PhaseTrainer(cfg,a.device,official,channel,wflow)
        path=a.out_dir/name/'generator.pt'
        train_stage(trainer,path,s['save_every'],a.resume,'edm' if name=='teacher' else 'standard',sigma)
        costs[name]=cost(trainer,path)
        if name=='teacher':
            teacher=trainer
            samplers['teacher']=TeacherImplant(trainer,heun,s['teacher_levels'])
            nfe['teacher']=2*s['teacher_levels']-1
        else:
            grid=s['flow_steps'] if name=='flow' else (s['ddim_steps'] if name=='diffusion' else [1])
            for steps in grid:
                key=f'{name}_{steps}'
                samplers[key]=FastImplant(trainer,steps)
                nfe[key]=steps
    for name,record in parents.items():
        state=torch.load(ROOT/record['path'],map_location='cpu',weights_only=False)
        if name=='multiplicative_sinkhorn':
            model=MultiplicativeGenerator(channel.n,state['trainer']['config']['parameters']).to(a.device)
            model.load_state_dict(state['trainer']['ema'])
            samplers[name]=DirectImplant(model)
            nfe[name]=1
        else:
            if state['identity']['channel']!=channel.description():
                raise ValueError('Structural physical law changed')
            model=SharedCovariance(mixture=name=='structural_mixture').to(a.device)
            model.load_state_dict(state['best'])
            samplers[name]=model.eval().requires_grad_(False)
            nfe[name]=None
    receivers,receiver_costs={},{}
    def fit_receivers(names):
        for seed in s['receiver_seeds']:
            for name in names:
                key=f'{name}_seed{seed}'
                receiver,_,work=train_receiver(channel,samplers[name],a.out_dir/key/'receiver.pt',a.device,
                    seed,s['receiver_updates'],s['receiver_batch'],s['save_every'],a.resume)
                receivers[key],receiver_costs[key]=receiver,work
    fit_receivers(['analytic','teacher'])
    gate_rows=paired_receivers(channel,receivers,a.device,s['validation_seed'],s['validation_blocks'],esnos=[10.])
    means={name:sum(gate_rows[0]['rows'][f'{name}_seed{seed}']['all']['ber']
                   for seed in s['receiver_seeds'])/len(s['receiver_seeds']) for name in ('analytic','teacher')}
    adequate=means['teacher']-means['analytic']<=.02
    gate=dict(manifest_sha256=identity,means=means,adequate=adequate,
              student_run=adequate or a.profile=='smoke',smoke_override=a.profile=='smoke',validation=gate_rows)
    gate_path=a.out_dir/'teacher_gate.json'
    if gate_path.exists():
        if not a.resume or json.loads(gate_path.read_text())!=gate:
            raise ValueError('Teacher gate changed')
    else:
        write_json(gate_path,gate)
    print(f'[teacher gate] {means}, adequate={adequate}, student_run={gate["student_run"]}',flush=True)
    if gate['student_run']:
        student=PhaseTrainer(replace(teacher.cfg,seed=s['seed']+10000),a.device,official,channel,wflow)
        frozen=teacher.ema.eval().requires_grad_(False)
        for model in (student.model,student.ema,student.target):
            model.load_state_dict(frozen.state_dict())
        path=a.out_dir/'consistency'/'generator.pt'
        train_stage(student,path,s['save_every'],a.resume,'cd',sigma,frozen)
        costs['consistency']=cost(student,path)
        costs['consistency']['including_teacher']=dict(seconds=student.train_seconds+teacher.train_seconds,
            oracle_outputs=student.counts['oracle_outputs']+teacher.counts['oracle_outputs'])
        for steps in (1,2):
            samplers[f'consistency_{steps}']=FastImplant(student,steps)
            nfe[f'consistency_{steps}']=steps
    fit_receivers([name for name in samplers if name not in ('analytic','teacher')])
    validation=paired_receivers(channel,receivers,a.device,s['validation_seed'],s['validation_blocks'],esnos=[10.])
    curves=paired_receivers(channel,receivers,a.device,s['test_seed'],s['test_blocks'],esnos=s['esnos'])
    energy={name:energy_structure(channel,sampler,a.device,s['energy_seed'],s['anchors'],s['samples'])
            for name,sampler in samplers.items()}
    latency={name:timings(sampler,channel.n,a.device,s['energy_seed']+1,[1,256],s['timing_repeats'])
             for name,sampler in samplers.items()}
    write_json(result_path,dict(manifest_sha256=identity,generators=costs,nfe=nfe,receiver_costs=receiver_costs,
        gate=gate,gate_sha256=sha256(gate_path),validation=validation,curves=curves,energy=energy,timings=latency,
        checkpoints={str(p.relative_to(a.out_dir)):sha256(p) for p in a.out_dir.rglob('*.pt')}))
    print(f'[complete] {result_path}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition',choices=('clean','interference'),required=True)
    p.add_argument('--profile',choices=('smoke','development'),default='development')
    p.add_argument('--device',default='cuda')
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--source-dir',type=Path,default=ROOT/'results/official_fast_sources_20261012')
    p.add_argument('--wflow-source',type=Path,default=ROOT/'results/official_sources_20261010/W-Flow')
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())
