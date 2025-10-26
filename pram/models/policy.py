from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, hidden_layers: int = 2):
        super().__init__()
        layers = []
        last = in_dim
        for _ in range(hidden_layers):
            layers += [nn.Linear(last, hidden_dim), nn.ReLU()]
            last = hidden_dim
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianDiagPolicy(nn.Module):
    """State-dependent diagonal Gaussian policy with bounded log-std.

    Note: We do not tanh-squash here to keep KL(π||πβ) closed-form.
    For env interaction, caller should clamp actions to env bounds.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
        log_std_bounds: Tuple[float, float] = (-5.0, 2.0),
    ):
        super().__init__()
        self.backbone = MLP(obs_dim, hidden_dim, hidden_layers)
        last_dim = hidden_dim if hidden_layers > 0 else obs_dim
        self.mu_head = nn.Linear(last_dim, act_dim)
        self.log_std_head = nn.Linear(last_dim, act_dim)
        self.log_std_bounds = log_std_bounds

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        mu = self.mu_head(h)
        log_std = self.log_std_head(h)
        log_std = torch.clamp(log_std, self.log_std_bounds[0], self.log_std_bounds[1])
        std = torch.exp(log_std)
        return mu, std

    def dist(self, obs: torch.Tensor):
        mu, std = self.forward(obs)
        return torch.distributions.Normal(mu, std)

    def log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        dist = self.dist(obs)
        logp = dist.log_prob(actions)
        return logp.sum(dim=-1)

    def entropy(self, obs: torch.Tensor) -> torch.Tensor:
        mu, std = self.forward(obs)
        # Entropy of diagonal Gaussian: 0.5 * sum(1 + log(2πσ^2))
        ent = 0.5 * torch.sum(1.0 + torch.log(2 * torch.pi * (std ** 2) + 1e-8), dim=-1)
        return ent

    def act(self, obs: torch.Tensor, deterministic: bool = False, clamp: Tuple[float, float] = (-1.0, 1.0)) -> torch.Tensor:
        dist = self.dist(obs)
        if deterministic:
            a = dist.mean
        else:
            a = dist.rsample()
        if clamp is not None:
            a = torch.clamp(a, clamp[0], clamp[1])
        return a
