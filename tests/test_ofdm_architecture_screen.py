from copy import deepcopy
import os
from pathlib import Path
import unittest

import torch

from conditional_drifting.application_channels import OFDMChannel, as_complex, as_real
from conditional_drifting.baselines.application_generators import FastConfig
from conditional_drifting.baselines.official_sources import load_sources
from conditional_drifting.sspa_update_screen import load_official
from scripts.ofdm_architecture_screen import ArchitectureTrainer, MultiplicativeGenerator, QueryChannel

DEVICE = os.environ.get('FAST_TEST_DEVICE', 'cpu')


class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        root = Path(__file__).resolve().parents[1]
        cls.official = load_sources(root/'results/official_fast_sources_20261012')
        cls.wflow = load_official(root/'results/official_sources_20261010/W-Flow')

    def test_multiplicative_law_and_gradient(self):
        model = MultiplicativeGenerator(128, 60000).to(DEVICE)
        x = torch.randn(4, 128, device=DEVICE, requires_grad=True)
        z = torch.randn(4, 256, device=DEVICE)
        y = model(z, condition=x)
        h, noise = as_complex(model.fading(z[:, :128])), as_complex(model.noise(z[:, 128:]))
        torch.testing.assert_close(y, as_real(as_complex(x)*h+noise))
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_fixed_pilot_output_independent_of_data(self):
        c = OFDMChannel()
        model = MultiplicativeGenerator(128, 60000).to(DEVICE)
        g = torch.Generator(device=DEVICE).manual_seed(71)
        a, b = c.inputs(16, DEVICE, g), c.inputs(16, DEVICE, g)
        z = torch.randn(16, 256, device=DEVICE)
        ya, yb = as_complex(model(z, condition=a)), as_complex(model(z, condition=b))
        torch.testing.assert_close(ya[:, c.pilot_indices], yb[:, c.pilot_indices], rtol=0, atol=0)

    def test_anchor_prefix_and_physical_stream(self):
        c = OFDMChannel(activity=.1)
        fresh, bank = [QueryChannel(c, DEVICE, 72, 4, size) for size in (0, 16)]
        g = torch.Generator(device=DEVICE).manual_seed(1000072)
        prefix = []
        for _ in range(4):
            a, b = fresh.inputs(4, DEVICE, g), bank.inputs(4, DEVICE, g)
            prefix.append(a)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(fresh.sample(a), bank.sample(b), rtol=0, atol=0)
        torch.testing.assert_close(bank.inputs(4, DEVICE, g), prefix[0], rtol=0, atol=0)

    def test_initialization_matching_and_exact_resume(self):
        c = OFDMChannel(activity=.1)
        cfg = FastConfig(family='sinkhorn', seed=73, batch_size=128, parameters=60000, updates=4)
        for arch in ('generic128','generic256','multiplicative256'):
            trainer = ArchitectureTrainer(cfg, DEVICE, self.official, c, self.wflow, arch, 4)
            trainer.step()
            parent = deepcopy(trainer.state())
            for _ in range(3):
                trainer.step()
            final = deepcopy(trainer.state())
            resumed = ArchitectureTrainer(cfg, DEVICE, self.official, c, self.wflow, arch, 4)
            resumed.restore(parent)
            for _ in range(3):
                resumed.step()
            for key, value in final['model'].items():
                torch.testing.assert_close(resumed.state()['model'][key], value, rtol=0, atol=0)
            torch.testing.assert_close(resumed.state()['queries']['noise_rng'], final['queries']['noise_rng'], rtol=0, atol=0)
            self.assertEqual(resumed.counts['oracle_outputs'], 512)
            self.assertEqual(resumed.counts['input_anchors'], 8)
            fresh = ArchitectureTrainer(cfg, DEVICE, self.official, c, self.wflow, arch, 0)
            fresh.step()
            for key, value in parent['model'].items():
                torch.testing.assert_close(fresh.state()['model'][key], value, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                fresh.restore(parent)


if __name__ == '__main__':
    unittest.main()
