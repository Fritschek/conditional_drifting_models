from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import unittest

import torch

from conditional_drifting.application_channels import OFDMChannel
from conditional_drifting.baselines.application_generators import FastConfig
from conditional_drifting.baselines.gan import _gradient_penalty
from conditional_drifting.baselines.official_sources import load_sources
from conditional_drifting.sspa_update_screen import load_official
from scripts.ofdm_architecture_screen import ArchitectureTrainer
from scripts.ofdm_wgan_gp import GPConfig, GPTrainer, DirectImplant

DEVICE = os.environ.get('FAST_TEST_DEVICE', 'cpu')


class GPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_conditional_gradient_penalty(self):
        class Linear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor([3.,4.], device=DEVICE))
            def score_y(self, y, x):
                return (y*self.w).sum(-1, keepdim=True)+1000*x.sum(-1, keepdim=True)
        critic = Linear()
        y, fake, x = [torch.randn(16,2,device=DEVICE) for _ in range(3)]
        gp = _gradient_penalty(critic, y, fake, x)
        torch.testing.assert_close(gp, torch.tensor(16.,device=DEVICE))
        gp.backward()
        torch.testing.assert_close(critic.w.grad, torch.tensor([4.8,6.4],device=DEVICE))

    def test_same_initialization_and_queries(self):
        root = Path(__file__).resolve().parents[1]
        official = load_sources(root/'results/official_fast_sources_20261012')
        wflow = load_official(root/'results/official_sources_20261010/W-Flow')
        cfg = GPConfig(parameters=60000, critic_parameters=60000, updates=5)
        physical = OFDMChannel(activity=.1)
        gp = GPTrainer(cfg, physical, DEVICE)
        sk = ArchitectureTrainer(FastConfig(family='sinkhorn',seed=cfg.seed,parameters=cfg.parameters,
            updates=5,batch_size=cfg.batch), DEVICE, official, physical, wflow,'multiplicative256')
        for k,v in gp.model.state_dict().items():
            torch.testing.assert_close(v, sk.model.state_dict()[k], rtol=0, atol=0)
        for _ in range(3):
            a,b = [t.channel.inputs(4,DEVICE,t.condition_rng).repeat_interleave(64,0) for t in (gp,sk)]
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            torch.testing.assert_close(gp.channel.sample(a),sk.channel.sample(b),rtol=0,atol=0)

    def test_schedule_isolation_and_resume(self):
        cfg = GPConfig(seed=83,parameters=60000,critic_parameters=60000,updates=10,batch=128)
        trainer = GPTrainer(cfg,OFDMChannel(),DEVICE)
        initial = deepcopy(trainer.model.state_dict())
        trainer.step()
        for k,v in initial.items():
            torch.testing.assert_close(v,trainer.model.state_dict()[k],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in trainer.model.parameters()))
        saved = deepcopy(trainer.state())
        for _ in range(9):
            trainer.step()
        final = deepcopy(trainer.state())
        resumed = GPTrainer(cfg,OFDMChannel(),DEVICE)
        resumed.restore(saved)
        for _ in range(9):
            resumed.step()
        for group in ('model','ema','critic'):
            for k,v in final[group].items():
                torch.testing.assert_close(v,resumed.state()[group][k],rtol=0,atol=0)
        self.assertEqual(resumed.counts,dict(oracle_outputs=1280,input_anchors=20,critic_updates=10,
            generator_updates=2,generator_anchor_visits=4,training_generated_outputs=1536))
        with self.assertRaises(ValueError):
            GPTrainer(replace(cfg,critic_steps=1),OFDMChannel(),DEVICE).restore(saved)
        x = torch.randn(4,128,device=DEVICE,requires_grad=True)
        DirectImplant(resumed.ema)(x).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(),0)


if __name__ == '__main__':
    unittest.main()
