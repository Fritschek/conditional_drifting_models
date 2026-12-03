import math
import os
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy

import torch

from conditional_drifting.application_channels import OFDMChannel, as_complex, as_real
from scripts.ofdm_structural_controls import SharedCovariance
from scripts.ofdm_measurements_v2 import paired_receivers, energy_structure
from scripts.run_ofdm_structural_controls import fit
from scripts.run_ofdm_budget_continuation import continue_training
from conditional_drifting.baselines.application_generators import FastConfig, FastTrainer
from conditional_drifting.baselines.official_sources import load_sources
from conditional_drifting.sspa_update_screen import load_official

DEVICE = os.environ.get('FAST_TEST_DEVICE', 'cpu')


class StructuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_complex_likelihood_against_real_gaussian(self):
        torch.manual_seed(81)
        m = SharedCovariance(tones=3).to(DEVICE)
        with torch.no_grad():
            m.factor.copy_(torch.randn_like(m.factor))
        x, y = torch.randn(4, 6, device=DEVICE), torch.randn(4, 6, device=DEVICE)
        xc = as_complex(x)
        c = xc[..., None]*m.covariance()*xc.conj()[..., None, :]+m.noise_levels()[0]*torch.eye(3, device=DEVICE)
        r = torch.zeros(4, 6, 6, device=DEVICE)
        r[:, 0::2, 0::2] = r[:, 1::2, 1::2] = c.real/2
        r[:, 0::2, 1::2], r[:, 1::2, 0::2] = -c.imag/2, c.imag/2
        r = (r+r.mT)/2
        expected = torch.distributions.MultivariateNormal(torch.zeros_like(y), covariance_matrix=r).log_prob(y)
        torch.testing.assert_close(m.log_prob(x, y), expected, rtol=1e-4, atol=2e-4)

    def test_mixture_likelihood_and_sampling(self):
        torch.manual_seed(82)
        m = SharedCovariance(tones=3, mixture=True).to(DEVICE)
        x = torch.zeros(100000, 6, device=DEVICE)
        y = m(x)
        weights, noise = m.log_weights().exp(), m.noise_levels()
        power = as_complex(y).abs().square()
        self.assertAlmostEqual(power.mean().item(), (weights*noise).sum().item(), delta=.01)
        expected_cross = (weights*noise.square()).sum()-(weights*noise).sum().square()
        empirical = (power[:, 0]*power[:, 1]).mean()-power[:, 0].mean()*power[:, 1].mean()
        self.assertAlmostEqual(empirical.item(), expected_cross.item(), delta=.01)
        expected = torch.logsumexp(torch.stack([-3*math.log(math.pi)-3*s.log()-
            as_complex(y[:10]).abs().square().sum(-1)/s for s in noise], -1)+weights.log(), -1)
        torch.testing.assert_close(m.log_prob(x[:10], y[:10]), expected)

    def test_input_gradient(self):
        m = SharedCovariance(tones=3, mixture=True).to(DEVICE)
        x = torch.randn(16, 6, device=DEVICE, requires_grad=True)
        m(x).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_observed_pair_initializer(self):
        c = OFDMChannel()
        g = torch.Generator(device=DEVICE).manual_seed(83)
        m = SharedCovariance().to(DEVICE)
        def pairs():
            for _ in range(32):
                x = c.inputs(1024, DEVICE, g)
                yield x, c.sample(x, generator=g)
        info = m.initialize(pairs())
        self.assertEqual(info['variable_tones'], 56)
        self.assertEqual(info['outputs'], 32768)
        self.assertAlmostEqual(m.noise_levels()[0].item(), .1, delta=.05)
        truth = c.frequency_covariance(DEVICE)
        self.assertLess(((m.covariance()-truth).norm()/truth.norm()).item(), .06)
        self.assertGreater(torch.linalg.eigvalsh(m.covariance()).min().item(), -1e-4)

    def test_paired_statistics_and_energy(self):
        c = OFDMChannel(activity=.1)
        class Constant(torch.nn.Module):
            def forward(self, y):
                return y.new_zeros(len(y), 56, 4)
        rows = paired_receivers(c, dict(a=Constant(), b=Constant()), DEVICE, 85,
                                blocks=128, batch=32, esnos=[10.])
        self.assertEqual(rows[0]['pairs'][0]['groups']['all']['paired_mc_se'], 0)
        group = rows[0]['rows']['a']
        self.assertEqual(group['all']['bit_errors'], group['active']['bit_errors']+group['inactive']['bit_errors'])
        m = energy_structure(c, c.sample, DEVICE, 86, anchors=2, samples=32)
        self.assertEqual(m['learned']['pooled']['count'], 64)
        self.assertEqual(len(m['learned']['per_anchor']), 2)

    def test_completed_fit_resume(self):
        c = OFDMChannel()
        settings = dict(initialization_outputs=512, validation_outputs=32,
                        fit_updates=2, fit_batch=16, validate_every=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fit.pt'
            a, info = fit(c, False, settings, path, DEVICE, False)
            saved = path.read_bytes()
            b, other = fit(c, False, settings, path, DEVICE, True)
            self.assertEqual(saved, path.read_bytes())
            self.assertEqual(info, other)
            torch.testing.assert_close(a.factor, b.factor, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                fit(c, False, dict(settings, fit_updates=3), path, DEVICE, True)

    def test_explicit_continuation_matches_uninterrupted(self):
        root = Path(__file__).resolve().parents[1]
        official = load_sources(root/'results/official_fast_sources_20261012')
        wflow = load_official(root/'results/official_sources_20261010/W-Flow')
        for family in ('sinkhorn', 'flow'):
            cfg = FastConfig(family=family, updates=2, batch_size=128, parameters=60000)
            trainer = FastTrainer(cfg, DEVICE, official, OFDMChannel(), wflow)
            trainer.step()
            trainer.step()
            parent = dict(trainer=deepcopy(trainer.state()), history=[], kind='standard')
            trainer.step()
            trainer.step()
            expected = deepcopy(trainer.model.state_dict())
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                continue_training(trainer, parent, folder, [2,3,4], dict(child='test'), False, save_every=1)
                for key, value in expected.items():
                    torch.testing.assert_close(trainer.model.state_dict()[key], value, rtol=0, atol=0)
                self.assertEqual(trainer.cfg.updates, 2)
                self.assertEqual(trainer.update, 4)
                saved = (folder/'latest.pt').read_bytes()
                continue_training(trainer, parent, folder, [2,3,4], dict(child='test'), True, save_every=1)
                self.assertEqual(saved, (folder/'latest.pt').read_bytes())


if __name__ == '__main__':
    unittest.main()
