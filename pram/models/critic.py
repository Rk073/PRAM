from typing import Tuple

import torch
import torch.nn as nn


class MLPQ(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256, hidden_layers: int = 2):
        super().__init__()
        layers = []
        last = obs_dim + act_dim
        for _ in range(hidden_layers):
            layers += [nn.Linear(last, hidden_dim), nn.ReLU()]
            last = hidden_dim
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        q = self.net(x)
        return q.squeeze(-1)


class MLPV(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 256, hidden_layers: int = 2):
        super().__init__()
        layers = []
        last = obs_dim
        for _ in range(hidden_layers):
            layers += [nn.Linear(last, hidden_dim), nn.ReLU()]
            last = hidden_dim
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        v = self.net(obs)
        return v.squeeze(-1)


class TwinQ(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256, hidden_layers: int = 2):
        super().__init__()
        self.q1 = MLPQ(obs_dim, act_dim, hidden_dim, hidden_layers)
        self.q2 = MLPQ(obs_dim, act_dim, hidden_dim, hidden_layers)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.q1(obs, act), self.q2(obs, act)

