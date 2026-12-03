"""Shared complex fading covariance, fitted only from observed input/output pairs."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from conditional_drifting.application_channels import as_complex, as_real, complex_normal


def inverse_softplus(value):
    return value + torch.log(-torch.expm1(-value))


class SharedCovariance(nn.Module):
    def __init__(self, tones=64, mixture=False):
        super().__init__()
        self.tones, self.mixture = tones, mixture
        self.factor = nn.Parameter(torch.view_as_real(torch.eye(tones, dtype=torch.complex64)))
        self.raw_noise = nn.Parameter(inverse_softplus(torch.tensor(.1)))
        if mixture:
            self.raw_gap = nn.Parameter(inverse_softplus(torch.tensor(.5)))
            self.logit = nn.Parameter(torch.tensor(math.log(.2/.8)))

    def covariance(self):
        factor = torch.view_as_complex(self.factor.contiguous())
        return factor @ factor.mH

    def noise_levels(self):
        low = F.softplus(self.raw_noise)+1e-5
        return torch.stack((low, low+F.softplus(self.raw_gap)+1e-5)) if self.mixture else low[None]

    def log_weights(self):
        if self.mixture:
            return torch.stack((F.logsigmoid(-self.logit), F.logsigmoid(self.logit)))
        return self.raw_noise.new_zeros(1)

    def log_prob(self, x, y):
        x, y = as_complex(x), as_complex(y)
        covariance = x[..., None]*self.covariance()*x.conj()[..., None, :]
        eye = torch.eye(self.tones, device=x.device)
        terms = []
        for noise in self.noise_levels():
            lower = torch.linalg.cholesky(covariance+noise*eye)
            solved = torch.linalg.solve_triangular(lower, y[..., None], upper=False)
            logdet = 2*lower.diagonal(dim1=-1, dim2=-2).real.log().sum(-1)
            terms.append(-self.tones*math.log(math.pi)-logdet-solved.abs().square().sum((-1, -2)))
        return torch.logsumexp(torch.stack(terms, -1)+self.log_weights(), -1)

    def forward(self, x, generator=None):
        factor = torch.view_as_complex(self.factor.contiguous())
        h = complex_normal((len(x), self.tones), x.device, generator) @ factor.T
        levels = self.noise_levels()
        if self.mixture:
            b = torch.rand(len(x), device=x.device, generator=generator) < self.logit.sigmoid()
            variance = levels[b.long()]
        else:
            variance = levels[0].expand(len(x))
        noise = complex_normal(h.shape, x.device, generator)*variance.sqrt()[:, None]
        return as_real(as_complex(x)*h+noise)

    @torch.no_grad()
    def initialize(self, batches):
        # Off-diagonal complex regression, with a common noise intercept from
        # variable-amplitude tones. Fixed pilots cannot identify that intercept.
        n, sx, sxx, sy, sxy, numerator, denominator = 0, 0, 0, 0, 0, 0, 0
        for x, y in batches:
            x, y = as_complex(x).to(torch.complex128), as_complex(y).to(torch.complex128)
            a, b = x.abs().square(), y.abs().square()
            u = x.conj()*y
            numerator = numerator + u.T @ u.conj()
            denominator = denominator + a.T @ a
            sx, sxx = sx+a.sum(0), sxx+a.square().sum(0)
            sy, sxy = sy+b.sum(0), sxy+(a*b).sum(0)
            n += len(x)
        spread = sxx-sx.square()/n
        variable = spread > n*1e-4
        if not variable.any():
            raise ValueError("Noise initialization requires variable-amplitude observations")
        slope = (sxy-sx*sy/n)/spread.clamp_min(1e-12)
        noise = ((sy-slope*sx)/n)[variable].mean().clamp_min(1e-4)
        diagonal = torch.where(variable, slope, (sy/n-noise)/(sx/n).clamp_min(1e-12))
        covariance = numerator/denominator.clamp_min(1e-12)
        covariance.diagonal().copy_(diagonal)
        covariance = (covariance+covariance.mH)/2
        values, vectors = torch.linalg.eigh(covariance)
        factor = vectors*values.clamp_min(0).sqrt()
        self.factor.copy_(torch.view_as_real(factor.to(torch.complex64)))
        self.raw_noise.copy_(inverse_softplus((noise*(.5 if self.mixture else 1.)).float()))
        if self.mixture:
            self.raw_gap.copy_(inverse_softplus((2.5*noise).float()))
        return dict(outputs=n, estimated_average_noise=noise.item(),
                    minimum_unprojected_eigenvalue=values.min().item(),
                    variable_tones=int(variable.sum()))

    @torch.no_grad()
    def description(self):
        return dict(parameters=sum(p.numel() for p in self.parameters()),
                    noise_levels=self.noise_levels().tolist(),
                    weights=self.log_weights().exp().tolist(),
                    covariance_trace=self.covariance().diagonal().real.sum().item())
