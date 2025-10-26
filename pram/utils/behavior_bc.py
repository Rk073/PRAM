from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim

from pram.models.policy import GaussianDiagPolicy


@dataclass
class BCConfig:
    lr: float = 3e-4
    epochs: int = 20
    batch_size: int = 1024


class BehaviorCloner:
    def __init__(self, obs_dim: int, act_dim: int, device: torch.device, hidden_dim: int = 256, hidden_layers: int = 2):
        self.device = device
        self.policy = GaussianDiagPolicy(obs_dim, act_dim, hidden_dim, hidden_layers).to(device)

    def fit(self, dataset: Dict[str, torch.Tensor], cfg: BCConfig) -> GaussianDiagPolicy:
        self.policy.train()
        opt = optim.Adam(self.policy.parameters(), lr=cfg.lr)
        obs = dataset["observations"].to(self.device)
        acts = dataset["actions"].to(self.device)
        n = obs.shape[0]
        idx = torch.arange(n, device=self.device)
        for ep in range(cfg.epochs):
            perm = idx[torch.randperm(n)]
            for start in range(0, n, cfg.batch_size):
                batch_idx = perm[start : start + cfg.batch_size]
                b_obs = obs[batch_idx]
                b_acts = acts[batch_idx]
                logp = self.policy.log_prob(b_obs, b_acts)
                loss = -logp.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        # Freeze
        for p in self.policy.parameters():
            p.requires_grad_(False)
        self.policy.eval()
        return self.policy

