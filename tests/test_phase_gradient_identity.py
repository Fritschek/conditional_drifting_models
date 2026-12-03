import unittest

import torch


class PhaseGradientTests(unittest.TestCase):
    def test_equal_samples_different_jacobians(self):
        theta=torch.tensor(.7,dtype=torch.float64,requires_grad=True)
        h=torch.tensor(.8+.3j,dtype=torch.complex128)
        noise=torch.tensor(-.2+.4j,dtype=torch.complex128)
        rotation=torch.exp(1j*theta)
        canonical_noise=rotation.detach().conj()*noise
        physical=rotation*h+noise
        canonical=rotation*(h+canonical_noise)
        torch.testing.assert_close(physical,canonical,rtol=0,atol=1e-15)
        for part in ('real','imag'):
            a=torch.autograd.grad(getattr(physical,part),theta,retain_graph=True)[0]
            b=torch.autograd.grad(getattr(canonical,part),theta,retain_graph=True)[0]
            torch.testing.assert_close(b-a,getattr(1j*noise,part),rtol=0,atol=1e-15)

    def test_expected_extra_loss_gradient(self):
        torch.set_num_threads(2)
        rng=torch.Generator().manual_seed(149411)
        n=262144
        active=torch.rand(n,generator=rng)<.1
        components=torch.randn(n,2,generator=rng,dtype=torch.float64)
        scale=torch.sqrt((.1+active.double())/2)
        noise=torch.complex(components[:,0]*scale,components[:,1]*scale)
        y=.6+.4j+noise
        # L(y)=softplus(Re(y)-.2)+.3 Im(y)^2.
        extra=torch.sigmoid(y.real-.2)*(-noise.imag)+.6*y.imag*noise.real
        for mask in (torch.ones_like(active),active,~active):
            values=extra[mask]
            se=values.std()/len(values)**.5
            self.assertLess(abs(values.mean()),6*se)
            self.assertGreater(values.square().mean(),0.)


if __name__=='__main__':
    unittest.main()
