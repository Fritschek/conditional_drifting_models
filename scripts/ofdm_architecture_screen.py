"""Versioned architecture and anchor-reuse intervention for OFDM Sinkhorn."""

from copy import deepcopy
import hashlib

import torch
from torch import nn

from conditional_drifting.application_channels import as_complex, as_real
from conditional_drifting.baselines.application_generators import FastTrainer, ChannelNetwork, mlp
from conditional_drifting.training import set_seed


class MultiplicativeGenerator(nn.Module):
    def __init__(self, n, parameters):
        super().__init__()
        self.n = n
        self.fading = mlp(n, n, parameters // 2)
        self.noise = mlp(n, n, parameters // 2)

    def forward(self, state, t=None, condition=None):
        if condition is None or state.shape[-1] != 2*self.n:
            raise ValueError('Expected input condition and two independent latent vectors')
        h = as_complex(self.fading(state[..., :self.n]))
        noise = as_complex(self.noise(state[..., self.n:]))
        return as_real(as_complex(condition)*h + noise)


class QueryChannel:
    def __init__(self, physical, device, seed, anchors, bank_size):
        self.physical, self.n = physical, physical.n
        self.bank_size, self.cursor = bank_size, 0
        self.noise_rng = torch.Generator(device=device).manual_seed(seed+2000000)
        self.bank, self.bank_hash = None, None
        if bank_size:
            if bank_size % anchors:
                raise ValueError('Anchor bank must divide into full anchor batches')
            rng = torch.Generator(device=device).manual_seed(seed+1000000)
            # Match the first fresh-input batches, including RNG call shapes.
            self.bank = torch.cat([physical.inputs(anchors, device, rng)
                                   for _ in range(bank_size//anchors)])
            self.bank_hash = hashlib.sha256(self.bank.cpu().numpy().tobytes()).hexdigest()

    def description(self):
        return dict(physical=self.physical.description(), bank_size=self.bank_size,
                    bank_sha256=self.bank_hash)

    def inputs(self, count, device, generator):
        if self.bank is None:
            return self.physical.inputs(count, device, generator)
        indices = (torch.arange(count, device=device)+self.cursor) % self.bank_size
        self.cursor = (self.cursor+count) % self.bank_size
        return self.bank[indices]

    def sample(self, x):
        return self.physical.sample(x, generator=self.noise_rng)

    def state(self):
        return dict(cursor=self.cursor, noise_rng=self.noise_rng.get_state(), bank_sha256=self.bank_hash)

    def restore(self, state):
        if state['bank_sha256'] != self.bank_hash:
            raise ValueError('Anchor bank changed')
        self.cursor = state['cursor']
        self.noise_rng.set_state(state['noise_rng'].cpu())


class ArchitectureTrainer(FastTrainer):
    def __init__(self, cfg, device, official, physical, wflow, architecture, bank_size=0):
        if cfg.family != 'sinkhorn' or architecture not in ('generic128', 'generic256', 'multiplicative256'):
            raise ValueError('Unsupported intervention')
        self.architecture = architecture
        channel = QueryChannel(physical, device, cfg.seed, cfg.batch_size//cfg.samples_per_input, bank_size)
        super().__init__(cfg, device, official, channel, wflow)
        self.latent_dim = self.n if architecture == 'generic128' else 2*self.n
        set_seed(cfg.seed)
        self.model = (MultiplicativeGenerator(self.n, cfg.parameters) if architecture == 'multiplicative256'
                      else ChannelNetwork(self.n, cfg.parameters, False, official.embedding,
                                          self.latent_dim)).to(device)
        self.ema = deepcopy(self.model).requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate,
                                           betas=(.9, .95), weight_decay=.01)
        # Initialization shape must not change training noise or physical queries.
        set_seed(cfg.seed+3000000)

    def state(self):
        return dict(super().state(), architecture=self.architecture, queries=self.channel.state())

    def restore(self, state):
        if state['architecture'] != self.architecture:
            raise ValueError('Architecture mismatch')
        super().restore(state)
        self.channel.restore(state['queries'])
