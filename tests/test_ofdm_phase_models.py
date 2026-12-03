from copy import deepcopy
import os
from pathlib import Path
import unittest

import torch

from conditional_drifting.application_channels import OFDMChannel,as_complex,as_real
from conditional_drifting.baselines.application_generators import FastConfig,ChannelNetwork
from conditional_drifting.baselines.official_sources import load_sources,definitions
from conditional_drifting.sspa_update_screen import load_official
from scripts.ofdm_phase_models import (PhaseNetwork,PhaseTrainer,CloudQueries,polar_condition,
                                      teacher_sampler,sample_edm_teacher)

DEVICE=os.environ.get('FAST_TEST_DEVICE','cpu')


class PhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.root=Path(__file__).resolve().parents[1]
        cls.official=load_sources(cls.root/'results/official_fast_sources_20261012')
        cls.wflow=load_official(cls.root/'results/official_sources_20261010/W-Flow')

    def test_phase_equivariance(self):
        x=torch.randn(8,128,device=DEVICE)
        phase=torch.exp(1j*torch.randn(8,64,device=DEVICE))
        rotated=as_real(as_complex(x)*phase)
        z=torch.randn_like(x)
        for timed in (False,True):
            model=PhaseNetwork(ChannelNetwork(128,60000,timed,self.official.embedding),timed).to(DEVICE)
            t=x.new_full((len(x),),200.)
            expected=as_real(as_complex(model(z,t,x))*phase)
            state=as_real(as_complex(z)*phase) if timed else z
            torch.testing.assert_close(model(state,t,rotated),expected,rtol=2e-5,atol=2e-6)

    def test_physical_covariance_and_zero(self):
        channel=OFDMChannel(activity=.1)
        x=torch.randn(8,128,device=DEVICE)
        a,phase=polar_condition(x)
        for active in (False,True):
            cov=channel.covariance(x,active)
            canonical=phase.conj().unsqueeze(-1)*cov*phase.unsqueeze(-2)
            torch.testing.assert_close(canonical,channel.covariance(a,active),rtol=2e-5,atol=2e-6)
        zero=torch.zeros_like(x,requires_grad=True)
        a,p=polar_condition(zero)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(p).all())
        (a.square().mean()+p.real.mean()).backward()
        self.assertTrue(torch.isfinite(zero.grad).all())

    def test_query_streams(self):
        channel=OFDMChannel(activity=.1)
        a,b=[CloudQueries(channel,DEVICE,91,128,64) for _ in range(2)]
        ga,gb=[torch.Generator(device=DEVICE).manual_seed(1000091) for _ in range(2)]
        for _ in range(3):
            xa=a.inputs(2,DEVICE,ga).repeat_interleave(64,0)
            xb=b.inputs(128,DEVICE,gb)
            torch.testing.assert_close(xa,xb,rtol=0,atol=0)
            torch.testing.assert_close(a.sample(xa),b.sample(xb),rtol=0,atol=0)
        self.assertEqual(a.anchor_draws,6)
        self.assertEqual(b.anchor_draws,6)

    def test_training_sampling_and_resume(self):
        energies=[]
        for family in ('sinkhorn','flow','diffusion','consistency'):
            cfg=FastConfig(family=family,seed=92,parameters=60000,updates=4,batch_size=128)
            t=PhaseTrainer(cfg,DEVICE,self.official,OFDMChannel(),self.wflow)
            t.step()
            saved=deepcopy(t.state())
            t.step()
            final=deepcopy(t.state())
            t.restore(saved)
            t.step()
            for group in ('model','ema'):
                for k,v in final[group].items():
                    torch.testing.assert_close(t.state()[group][k],v,rtol=0,atol=0)
            self.assertEqual(t.counts['input_anchors'],4)
            self.assertEqual(t.counts['oracle_outputs'],256)
            energies.append(t.input_energy_sum)
            x=torch.randn(4,128,device=DEVICE,requires_grad=True)
            steps=5 if family=='diffusion' else (4 if family=='flow' else 1)
            y=t.sample(x,steps)
            self.assertTrue(torch.isfinite(y).all())
            y.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            if family=='consistency':
                self.assertTrue(torch.isfinite(t.sample(x,2)).all())
            with self.assertRaises(ValueError):
                t.restore(dict(saved,representation='wrong'))
        for energy in energies[1:]:
            self.assertAlmostEqual(energy/energies[0],1.,places=5)

    def test_teacher_student_path(self):
        cfg=FastConfig(family='consistency',seed=93,parameters=60000,updates=4,batch_size=128)
        t=PhaseTrainer(cfg,DEVICE,self.official,OFDMChannel(),self.wflow)
        ns=dict(vars(self.official.cm))
        definitions(self.root/'results/official_fast_sources_20261012/consistency_models/cm/resample.py',
                    ('LogNormalSampler',),ns)
        sampler=ns['LogNormalSampler']()
        t.edm_step('edm',sampler)
        teacher=deepcopy(t.ema).requires_grad_(False)
        t.edm_step('cd',sampler,teacher)
        self.assertEqual(t.counts['input_anchors'],4)
        self.assertEqual(t.counts['oracle_outputs'],256)
        self.assertEqual(t.counts['teacher_network_outputs'],256)
        reference=PhaseTrainer(cfg,DEVICE,self.official,OFDMChannel(),self.wflow)
        reference.step()
        reference.step()
        self.assertAlmostEqual(t.input_energy_sum/reference.input_energy_sum,1.,places=5)
        saved=deepcopy(t.state())
        t.edm_step('cd',sampler,teacher)
        final=deepcopy(t.state())
        t.restore(saved)
        t.edm_step('cd',sampler,teacher)
        for group in ('model','ema','target'):
            for key,value in final[group].items():
                torch.testing.assert_close(value,t.state()[group][key],rtol=0,atol=0)

    def test_teacher_sampling(self):
        cfg=FastConfig(family='consistency',seed=94,parameters=60000,updates=4,batch_size=128)
        t=PhaseTrainer(cfg,DEVICE,self.official,OFDMChannel(),self.wflow)
        heun=teacher_sampler(self.official,self.root/'results/official_fast_sources_20261012')
        x=torch.randn(4,128,device=DEVICE,requires_grad=True)
        z=torch.randn_like(x)
        calls=[]
        hook=t.ema.register_forward_hook(lambda *args:calls.append(1))
        y=sample_edm_teacher(t,x,heun,steps=4,noise=z)
        hook.remove()
        self.assertEqual(len(calls),7)
        self.assertTrue(torch.isfinite(y).all())
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        phase=torch.exp(1j*torch.randn(4,64,device=DEVICE))
        rotated=sample_edm_teacher(t,as_real(as_complex(x)*phase),heun,steps=4,
                                   noise=as_real(as_complex(z)*phase))
        torch.testing.assert_close(rotated,as_real(as_complex(y)*phase),rtol=2e-4,atol=2e-4)
        sigmas=self.official.cm.get_sigmas_karras(4,.002,80,device=DEVICE)
        unbounded=heun(lambda state,sigma:torch.full_like(state,2.),z*80,sigmas,torch)
        torch.testing.assert_close(unbounded,torch.full_like(unbounded,2.))


if __name__=='__main__':
    unittest.main()
