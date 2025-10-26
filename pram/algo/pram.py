from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from pram.models.policy import GaussianDiagPolicy
from pram.models.critic import TwinQ, MLPV


def kl_diag_gaussians(mu_p, std_p, mu_q, std_q):
    """KL(N_p || N_q) for diagonal Gaussian, summed over dims."""
    var_p = std_p ** 2
    var_q = std_q ** 2
    t1 = torch.sum(var_p / var_q, dim=-1)
    t2 = torch.sum(((mu_q - mu_p) ** 2) / var_q, dim=-1)
    t3 = torch.sum(torch.log(var_q) - torch.log(var_p), dim=-1)
    k = mu_p.shape[-1]
    kl = 0.5 * (t1 + t2 - k + t3)
    return kl


@dataclass
class PRAMConfig:
    obs_dim: int
    act_dim: int
    hidden_dim: int = 256
    hidden_layers: int = 2
    lr: float = 3e-4
    gamma: float = 0.99
    beta_awr: float = 3.0
    lambda_pref: float = 1.0
    eta_pref: float = 0.5
    polyak: float = 0.995
    kl_budget: float = 0.05
    alpha_lr: float = 1e-3
    tau_lr: float = 1e-3
    target_entropy: float = -1.0  # scaled by act_dim externally
    use_pref: bool = True
    use_kl: bool = True


class PRAMLearner:
    def __init__(
        self,
        cfg: PRAMConfig,
        device: torch.device,
        behavior_policy: GaussianDiagPolicy,
    ):
        self.device = device
        self.cfg = cfg
        self.policy = GaussianDiagPolicy(cfg.obs_dim, cfg.act_dim, cfg.hidden_dim, cfg.hidden_layers).to(device)
        self.behavior = behavior_policy.to(device)
        for p in self.behavior.parameters():
            p.requires_grad_(False)
        self.q = TwinQ(cfg.obs_dim, cfg.act_dim, cfg.hidden_dim, cfg.hidden_layers).to(device)
        self.q_targ = TwinQ(cfg.obs_dim, cfg.act_dim, cfg.hidden_dim, cfg.hidden_layers).to(device)
        self.q_targ.load_state_dict(self.q.state_dict())
        self.v = MLPV(cfg.obs_dim, cfg.hidden_dim, cfg.hidden_layers).to(device)

        self.pi_opt = optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.q_opt = optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.v_opt = optim.Adam(self.v.parameters(), lr=cfg.lr)

        self.log_alpha = torch.tensor(0.0, device=device)
        self.alpha = self.log_alpha.exp().item()
        self.log_tau = torch.tensor(0.0, device=device)
        self.tau = self.log_tau.exp().item()
        self.target_entropy = cfg.target_entropy

    @torch.no_grad()
    def soft_update_targets(self):
        tau = 1.0 - self.cfg.polyak
        for tp, p in zip(self.q_targ.parameters(), self.q.parameters()):
            tp.mul_(self.cfg.polyak)
            tp.add_(p * tau)

    def update(self, batch: Dict[str, torch.Tensor], pref_batch: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
        obs = batch["observations"].to(self.device)
        acts = batch["actions"].to(self.device)
        rews = batch["rewards"].to(self.device).squeeze(-1)
        next_obs = batch["next_observations"].to(self.device)
        dones = batch["terminals"].to(self.device).squeeze(-1)

        # Critic update (TD target via V)
        with torch.no_grad():
            v_next = self.v(next_obs)
            y = rews + self.cfg.gamma * (1.0 - dones) * v_next
        q1, q2 = self.q(obs, acts)
        q_loss = 0.5 * ((q1 - y) ** 2 + (q2 - y) ** 2).mean()
        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        self.q_opt.step()

        # Value update: E_{a~pi}[Q - alpha log pi]
        with torch.no_grad():
            a_pi = self.policy.act(obs, deterministic=False, clamp=None)
            logp_a = self.policy.log_prob(obs, a_pi)
            q1_pi, q2_pi = self.q(obs, a_pi)
            q_pi = torch.min(q1_pi, q2_pi)
            adv_pi = q_pi - self.alpha * logp_a
        v = self.v(obs)
        v_loss = 0.5 * ((v - adv_pi) ** 2).mean()
        self.v_opt.zero_grad(set_to_none=True)
        v_loss.backward()
        self.v_opt.step()

        # Advantage for AWR weights
        with torch.no_grad():
            q1_b, q2_b = self.q(obs, acts)
            q_b = torch.min(q1_b, q2_b)
            v_b = self.v(obs)
            A = q_b - v_b
            w = torch.exp(A / self.cfg.beta_awr).clamp(max=100.0)

        # AWR loss
        logp_bc = self.policy.log_prob(obs, acts)
        loss_awr = -(w.detach() * logp_bc).mean()

        # Preference loss (DPO-style) over windows
        loss_pref = torch.tensor(0.0, device=self.device)
        if self.cfg.use_pref and pref_batch is not None:
            xs = pref_batch["x_states"].to(self.device)  # (B, H, obs)
            yw = pref_batch["y_w_actions"].to(self.device)  # (B, H, act)
            yl = pref_batch["y_l_actions"].to(self.device)
            B, H, _ = xs.shape
            xs_flat = xs.reshape(B * H, -1)
            # Compute log probs per step then sum over H
            mu, std = self.policy.forward(xs_flat)
            dist = torch.distributions.Normal(mu, std)
            logp_w = dist.log_prob(yw.reshape(B * H, -1)).sum(dim=-1).reshape(B, H).sum(dim=-1)
            logp_l = dist.log_prob(yl.reshape(B * H, -1)).sum(dim=-1).reshape(B, H).sum(dim=-1)
            logits = (logp_w - logp_l) / self.cfg.lambda_pref
            loss_pref = -torch.nn.functional.logsigmoid(logits).mean()

        # KL(π||πβ)
        kl = torch.tensor(0.0, device=self.device)
        if self.cfg.use_kl:
            with torch.no_grad():
                mu_pi, std_pi = self.policy.forward(obs)
                mu_b, std_b = self.behavior.forward(obs)
            kl = kl_diag_gaussians(mu_pi, std_pi, mu_b, std_b).mean()

        # Entropy term (analytic)
        ent = self.policy.entropy(obs).mean()

        # Final actor loss
        loss_actor = loss_awr + (self.cfg.eta_pref * loss_pref if self.cfg.use_pref else 0.0) + (
            self.tau * kl if self.cfg.use_kl else 0.0
        ) - self.alpha * ent
        self.pi_opt.zero_grad(set_to_none=True)
        loss_actor.backward()
        self.pi_opt.step()

        # Dual updates (projected GD in log-space for positivity)
        with torch.no_grad():
            # α update to match target entropy
            self.log_alpha += self.cfg.alpha_lr * (ent - self.target_entropy)
            self.log_alpha.clamp_(min=-20.0, max=5.0)
            self.alpha = float(self.log_alpha.exp().item())
            # τ update to keep KL <= budget
            if self.cfg.use_kl:
                self.log_tau += self.cfg.tau_lr * (kl - self.cfg.kl_budget)
                self.log_tau.clamp_(min=-20.0, max=5.0)
                self.tau = float(self.log_tau.exp().item())

        self.soft_update_targets()

        return {
            "q_loss": float(q_loss.item()),
            "v_loss": float(v_loss.item()),
            "actor_loss": float(loss_actor.item()),
            "loss_pref": float(loss_pref.item()),
            "kl": float(kl.item()),
            "entropy": float(ent.item()),
            "alpha": self.alpha,
            "tau": self.tau,
        }
