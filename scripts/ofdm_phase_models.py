"""Common phase structure for observed-output flow, diffusion and drifting."""

from copy import deepcopy
import torch
from torch import nn

from conditional_drifting.application_channels import as_complex, as_real
from conditional_drifting.baselines.application_generators import FastTrainer
from conditional_drifting.baselines.official_sources import definitions, verify_checkout
from scripts.ofdm_architecture_screen import QueryChannel


def polar_condition(x):
    xc = as_complex(x)
    amplitude = xc.abs()
    nonzero = amplitude > 0
    phase = xc/torch.where(nonzero, amplitude, torch.ones_like(amplitude))
    phase = torch.where(nonzero, phase, torch.ones_like(phase))
    canonical = as_real(torch.complex(amplitude, torch.zeros_like(amplitude)))
    return canonical, phase


class PhaseNetwork(nn.Module):
    def __init__(self, base, state_is_output):
        super().__init__()
        self.base, self.state_is_output = base, state_is_output

    def forward(self, state, t=None, condition=None):
        if condition is None:
            raise ValueError('Condition required')
        amplitude, phase = polar_condition(condition)
        if self.state_is_output:
            state = as_real(as_complex(state)*phase.conj())
        output = self.base(state, t, amplitude)
        return as_real(as_complex(output)*phase)


class CloudQueries(QueryChannel):
    def __init__(self, physical, device, seed, batch, samples):
        if samples <= 0 or batch <= 0 or batch % samples or batch < samples:
            raise ValueError('Incomplete repeated-input cloud')
        super().__init__(physical, device, seed, batch//samples, 0)
        self.batch, self.samples, self.anchor_draws = batch, samples, 0

    def inputs(self, count, device, generator):
        anchors = self.batch//self.samples
        if count not in (anchors,self.batch):
            raise ValueError('Unexpected query batch')
        x = super().inputs(anchors,device,generator)
        self.anchor_draws += anchors
        return x.repeat_interleave(self.samples,0) if count==self.batch else x

    def description(self):
        return dict(super().description(), batch=self.batch, samples=self.samples)

    def state(self):
        return dict(super().state(), anchor_draws=self.anchor_draws)

    def restore(self,state):
        super().restore(state)
        self.anchor_draws=state['anchor_draws']


class PhaseTrainer(FastTrainer):
    def __init__(self,cfg,device,official,physical,wflow=None):
        if cfg.family not in ('sinkhorn','flow','diffusion','consistency'):
            raise ValueError('Unsupported phase-adapted family')
        channel=CloudQueries(physical,device,cfg.seed,cfg.batch_size,cfg.samples_per_input)
        super().__init__(cfg,device,official,channel,wflow)
        timed=cfg.family!='sinkhorn'
        # Wrapping retains the original parameter objects and optimizer references.
        self.model=PhaseNetwork(self.model,timed)
        self.ema=PhaseNetwork(self.ema,timed)
        if self.target is not None:
            self.target=PhaseNetwork(self.target,timed)

    def step(self):
        energy_before=self.input_energy_sum
        row=super().step()
        if self.cfg.family!='sinkhorn':
            # The base trainer sees repeated rows; report energy per anchor draw.
            self.input_energy_sum=energy_before+(self.input_energy_sum-energy_before)/self.cfg.samples_per_input
        self.counts['input_anchors']=self.channel.anchor_draws
        return row

    def edm_step(self,kind,sigma_sampler,teacher=None):
        energy_before=self.input_energy_sum
        row=super().edm_step(kind,sigma_sampler,teacher)
        self.input_energy_sum=energy_before+(self.input_energy_sum-energy_before)/self.cfg.samples_per_input
        self.counts['input_anchors']=self.channel.anchor_draws
        return row

    def state(self):
        return dict(super().state(),representation='phase_covariant_v1',queries=self.channel.state())

    def restore(self,state):
        if state.get('representation')!='phase_covariant_v1':
            raise ValueError('Phase representation mismatch')
        super().restore(state)
        self.channel.restore(state['queries'])


def teacher_sampler(official, source_root):
    record=official.records['consistency_models']
    if verify_checkout(source_root/'consistency_models',record['commit'])!=record['files']:
        raise ValueError('Teacher solver source changed')
    namespace=dict(vars(official.cm))
    definitions(source_root/'consistency_models/cm/karras_diffusion.py',
                ('to_d','sample_heun'),namespace)
    return namespace['sample_heun'].__wrapped__


def sample_edm_teacher(trainer, x, heun, steps=40, noise=None, model=None):
    if trainer.cfg.family!='consistency' or steps<2:
        raise ValueError('An EDM teacher and at least two noise levels are required')
    c=trainer.cfg
    model=trainer.ema if model is None else model
    cm=trainer.official.cm
    denoiser=cm.KarrasDenoiser(sigma_data=c.consistency_sigma_data,
                             distillation=False,loss_norm='l2',weight_schedule='karras')
    sigmas=cm.get_sigmas_karras(steps,c.consistency_sigma_min,c.consistency_sigma_max,
                              device=x.device)
    noise=torch.randn_like(x) if noise is None else noise
    if noise.shape!=x.shape:
        raise ValueError('Teacher latent shape must match the output block')
    denoise=lambda state,sigma:denoiser.denoise(model,state,sigma,condition=x)[1]
    # Use the upstream solver directly: its image wrapper clips channel outputs.
    return heun(denoise,noise*c.consistency_sigma_max,sigmas,torch,s_churn=0.)


class TeacherImplant(nn.Module):
    def __init__(self, trainer, heun, steps):
        super().__init__()
        self.trainer,self.heun,self.steps=trainer,heun,steps
        self.model=deepcopy(trainer.ema).eval().requires_grad_(False)

    def forward(self,x):
        return sample_edm_teacher(self.trainer,x,self.heun,self.steps,model=self.model)
