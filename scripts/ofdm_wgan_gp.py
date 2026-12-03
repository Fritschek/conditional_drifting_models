"""Structure-matched WGAN-GP without changing frozen application adapters."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from conditional_drifting.baselines.application_generators import mlp
from conditional_drifting.baselines.gan import _gradient_penalty
from conditional_drifting.sspa_trajectory import rng_state, restore_rng
from conditional_drifting.training import set_seed
from scripts.ofdm_architecture_screen import MultiplicativeGenerator, QueryChannel


@dataclass(frozen=True)
class GPConfig:
    seed: int = 19411
    parameters: int = 600000
    critic_parameters: int = 600000
    critic_steps: int = 5
    updates: int = 10000
    batch: int = 256
    samples_per_input: int = 64
    learning_rate: float = .0001
    penalty: float = 10.
    ema_decay: float = .999

    def __post_init__(self):
        if min(self.parameters, self.critic_parameters, self.critic_steps, self.updates,
               self.batch, self.samples_per_input) <= 0:
            raise ValueError('Positive capacities and counts required')
        if self.batch % self.samples_per_input or self.updates % self.critic_steps:
            raise ValueError('Incomplete cloud or critic/generator cycle')
        if self.learning_rate <= 0 or self.penalty <= 0 or not 0 <= self.ema_decay < 1:
            raise ValueError('Invalid optimization settings')


class ConditionalCritic(nn.Module):
    def __init__(self, n, parameters):
        super().__init__()
        self.net = mlp(2*n, 1, parameters, lambda: nn.LeakyReLU(.2))

    def score_y(self, y, x):
        return self.net(torch.cat((y, x), -1))


class GPTrainer:
    def __init__(self, cfg, physical, device):
        self.cfg, self.device = cfg, torch.device(device)
        self.n, self.latent_dim = physical.n, 2*physical.n
        self.channel = QueryChannel(physical, device, cfg.seed, cfg.batch//cfg.samples_per_input, 0)
        self.condition_rng = torch.Generator(device=device).manual_seed(cfg.seed+1000000)
        set_seed(cfg.seed)
        self.model = MultiplicativeGenerator(self.n, cfg.parameters).to(device)
        self.ema = deepcopy(self.model).requires_grad_(False)
        set_seed(cfg.seed+4000000)
        self.critic = ConditionalCritic(self.n, cfg.critic_parameters).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate, betas=(0.,.9))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.learning_rate, betas=(0.,.9))
        self.update, self.train_seconds = 0, 0.
        self.counts = dict(oracle_outputs=0, input_anchors=0, critic_updates=0, generator_updates=0,
                           generator_anchor_visits=0, training_generated_outputs=0)
        set_seed(cfg.seed+3000000)

    def step(self):
        c = self.cfg
        anchors = c.batch//c.samples_per_input
        x = self.channel.inputs(anchors, self.device, self.condition_rng).repeat_interleave(c.samples_per_input, 0)
        y = self.channel.sample(x)
        with torch.no_grad():
            fake = self.model(torch.randn(c.batch, self.latent_dim, device=self.device), condition=x)
        real_score, fake_score = self.critic.score_y(y, x).mean(), self.critic.score_y(fake, x).mean()
        gp = _gradient_penalty(self.critic, y, fake, x)
        loss_d = fake_score-real_score+c.penalty*gp
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss_d.backward()
        norm_d = nn.utils.clip_grad_norm_(self.critic.parameters(), float('inf'), error_if_nonfinite=True)
        self.critic_optimizer.step()
        self.counts['training_generated_outputs'] += c.batch
        row = dict(critic_loss=loss_d.item(), penalty=gp.item(),
                   critic_gap=(real_score-fake_score).item(), critic_gradient_norm=norm_d.item())
        if (self.update+1) % c.critic_steps == 0:
            self.critic.requires_grad_(False)
            try:
                fake = self.model(torch.randn(c.batch, self.latent_dim, device=self.device), condition=x)
                loss_g = -self.critic.score_y(fake, x).mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss_g.backward()
                norm_g = nn.utils.clip_grad_norm_(self.model.parameters(), 2., error_if_nonfinite=True)
                self.optimizer.step()
                with torch.no_grad():
                    for ema, value in zip(self.ema.parameters(), self.model.parameters()):
                        ema.lerp_(value, 1-c.ema_decay)
                row.update(generator_loss=loss_g.item(), generator_gradient_norm=norm_g.item())
                self.counts['generator_updates'] += 1
                self.counts['generator_anchor_visits'] += anchors
                self.counts['training_generated_outputs'] += c.batch
            finally:
                self.critic.requires_grad_(True)
        self.counts['oracle_outputs'] += c.batch
        self.counts['input_anchors'] += anchors
        self.counts['critic_updates'] += 1
        self.update += 1
        row['update'] = self.update
        if not all(math.isfinite(v) for v in row.values()):
            raise FloatingPointError('Nonfinite WGAN-GP update')
        return row

    def state(self):
        return dict(config=asdict(self.cfg), channel=self.channel.description(),
            model=self.model.state_dict(), ema=self.ema.state_dict(), critic=self.critic.state_dict(),
            optimizer=self.optimizer.state_dict(), critic_optimizer=self.critic_optimizer.state_dict(),
            update=self.update, counts=dict(self.counts), train_seconds=self.train_seconds,
            condition_rng=self.condition_rng.get_state(), queries=self.channel.state(), rng=rng_state())

    def restore(self, state):
        if state['config'] != asdict(self.cfg) or state['channel'] != self.channel.description():
            raise ValueError('WGAN-GP configuration mismatch')
        for name in ('model','ema','critic','optimizer','critic_optimizer'):
            getattr(self, name).load_state_dict(state[name])
        self.update, self.counts, self.train_seconds = state['update'], dict(state['counts']), state['train_seconds']
        self.condition_rng.set_state(state['condition_rng'].cpu())
        self.channel.restore(state['queries'])
        restore_rng(state['rng'])


class DirectImplant(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = deepcopy(model).eval().requires_grad_(False)

    def forward(self, x):
        z = torch.randn(len(x), 2*x.shape[-1], device=x.device, dtype=x.dtype)
        return self.model(z, condition=x)
