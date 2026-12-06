"""Policy / value networks.

HPAEncoder implements Fig. 2:
  history tokens o_{t-H+1..t} (15-d) and preview tokens p_{t+1..t+P} (6-d)
  -> PreProcNorm  (Linear -> LayerNorm -> ReLU, Eqs. 10-13)
  -> + sinusoidal positional encoding (Eq. 17) + type embedding (Eqs. 18-19)
  -> N x Transformer encoder block (MHA, Add&Norm, FFN, Add&Norm; Eqs. 14-16)
  -> readout r = f_{H-1}  (Eq. 22)
Actor head: mu = tanh(W r + b) (Eq. 23 + Sec. 3.3.2), per-axis learnable log std.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn


def sinusoidal_pe(L: int, d: int) -> torch.Tensor:
    pos = torch.arange(L, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, dtype=torch.float32)
    div = torch.pow(10000.0, i / d)
    pe = torch.zeros(L, d)
    pe[:, 0::2] = torch.sin(pos / div)
    pe[:, 1::2] = torch.cos(pos / div)
    return pe


class PreProcNorm(nn.Module):
    """z = Wx + b ; LN(z) ; ReLU   (Fig. 1)."""

    def __init__(self, n_in: int, d: int, enabled: bool = True):
        super().__init__()
        self.lin = nn.Linear(n_in, d)
        self.enabled = enabled
        self.ln = nn.LayerNorm(d) if enabled else None

    def forward(self, x):
        z = self.lin(x)
        if self.enabled:
            z = torch.relu(self.ln(z))
        return z


class HPAEncoder(nn.Module):
    def __init__(self, obs_dim=15, prev_dim=6, H=64, P=128, d=64, n_layers=2, n_heads=4,
                 d_ff=128, dropout=0.1, use_preprocnorm=True, use_type_enc=True, **_):
        super().__init__()
        self.H, self.P, self.d = H, P, d
        self.hist_proj = PreProcNorm(obs_dim, d, use_preprocnorm)
        self.prev_proj = PreProcNorm(prev_dim, d, use_preprocnorm)
        self.register_buffer("pe", sinusoidal_pe(H + P, d), persistent=False)
        self.use_type_enc = use_type_enc
        if use_type_enc:
            self.type_emb = nn.Embedding(2, d)  # E in R^{2 x d}
            self.register_buffer("tau", torch.cat([torch.zeros(H), torch.ones(P)]).long(), persistent=False)
        layer = nn.TransformerEncoderLayer(d, n_heads, d_ff, dropout, activation="relu",
                                           batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

    def forward(self, hist, prev):
        # hist: (B, H, obs_dim)  prev: (B, P, prev_dim)
        u = torch.cat([self.hist_proj(hist), self.prev_proj(prev)], dim=1)  # (B, L, d)
        u = u + self.pe
        if self.use_type_enc:
            u = u + self.type_emb(self.tau)
        f = self.encoder(u)               # Eq. (21)
        return f[:, self.H - 1]           # Eq. (22)  r = f_{H-1}


class MLPEncoder(nn.Module):
    """Standard PPO baseline: the same sequence input, flattened, 2 FC layers."""

    def __init__(self, obs_dim=15, prev_dim=6, H=64, P=128, hidden=256, **_):
        super().__init__()
        self.d = hidden
        self.net = nn.Sequential(nn.Linear(H * obs_dim + P * prev_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh())

    def forward(self, hist, prev):
        return self.net(torch.cat([hist.flatten(1), prev.flatten(1)], dim=1))


def make_encoder(kind: str, **kw):
    if kind == "hpa":
        return HPAEncoder(**kw)
    if kind == "mlp":
        return MLPEncoder(**kw)
    raise ValueError(kind)


class ActorCritic(nn.Module):
    def __init__(self, arch="hpa", act_dim=3, log_std_init=-0.5, critic_arch=None, **kw):
        super().__init__()
        self.actor_enc = make_encoder(arch, **kw)
        self.critic_enc = make_encoder(critic_arch or arch, **kw)
        self.mu_head = nn.Linear(self.actor_enc.d, act_dim)
        self.v_head = nn.Linear(self.critic_enc.d, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))
        nn.init.orthogonal_(self.mu_head.weight, 0.01)
        nn.init.zeros_(self.mu_head.bias)
        nn.init.orthogonal_(self.v_head.weight, 1.0)
        nn.init.zeros_(self.v_head.bias)

    def dist(self, hist, prev):
        mu = torch.tanh(self.mu_head(self.actor_enc(hist, prev)))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, hist, prev):
        return self.v_head(self.critic_enc(hist, prev)).squeeze(-1)

    @torch.no_grad()
    def act(self, hist, prev, deterministic=False):
        d = self.dist(hist, prev)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1), self.value(hist, prev)
