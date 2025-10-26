import argparse
import json
from pathlib import Path

import torch
import numpy as np

from pram.envs.minari_loader import make_env, identity_score
from pram.models.policy import GaussianDiagPolicy
from pram.algo.pram import PRAMLearner, PRAMConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=100_000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env(args.env)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location=device)
    policy = GaussianDiagPolicy(obs_dim, act_dim).to(device)
    policy.load_state_dict(ckpt["policy"])

    # Rebuild learner with frozen behavior as current policy (safety during online)
    behavior = GaussianDiagPolicy(obs_dim, act_dim).to(device)
    behavior.load_state_dict(ckpt["policy"])  # use offline policy as initial behavior proxy
    cfg_raw = ckpt.get("config", {})
    pram_cfg = PRAMConfig(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=cfg_raw.get("hidden_dim", 256),
        hidden_layers=cfg_raw.get("hidden_layers", 2),
        lr=cfg_raw.get("lr", 3e-4),
        gamma=cfg_raw.get("gamma", 0.99),
        beta_awr=cfg_raw.get("beta_awr", 3.0),
        lambda_pref=cfg_raw.get("lambda_pref", 1.0),
        eta_pref=cfg_raw.get("eta_pref", 0.5),
        polyak=cfg_raw.get("polyak", 0.995),
        kl_budget=cfg_raw.get("kl_budget", 0.05),
        alpha_lr=cfg_raw.get("alpha_lr", 1e-3),
        tau_lr=cfg_raw.get("tau_lr", 1e-3),
        target_entropy=cfg_raw.get("target_entropy_scale", -1.0) * float(act_dim),
    )
    learner = PRAMLearner(pram_cfg, device, behavior)
    learner.policy.load_state_dict(ckpt["policy"])  # start from offline policy
    if "q" in ckpt:
        learner.q.load_state_dict(ckpt["q"])
        learner.q_targ.load_state_dict(learner.q.state_dict())
    if "v" in ckpt:
        learner.v.load_state_dict(ckpt["v"])
    if "alpha" in ckpt:
        learner.alpha = float(ckpt["alpha"])
    if "tau" in ckpt:
        learner.tau = float(ckpt["tau"])

    # Online loop with replay of recent transitions only (simple buffer)
    from collections import deque
    import random

    buffer = deque(maxlen=100000)
    obs, _ = env.reset()
    obs = torch.from_numpy(obs).float()

    for step in range(1, args.steps + 1):
        with torch.no_grad():
            act = learner.policy.act(obs.unsqueeze(0).to(device), deterministic=False, clamp=(-1.0, 1.0)).cpu()[0]
        nobs, rew, term, trunc, _ = env.step(act.numpy())
        done = term or trunc
        buffer.append((obs.numpy(), act.numpy(), np.array([rew], dtype=np.float32), nobs.copy(), np.array([done], dtype=np.float32)))
        obs = torch.from_numpy(nobs).float()
        if done:
            obs, _ = env.reset()
            obs = torch.from_numpy(obs).float()

        # Learn from online buffer once we have enough samples
        if len(buffer) >= 2048:
            batch = random.sample(buffer, k=1024)
            import numpy as np

            batch_np = {
                "observations": np.stack([b[0] for b in batch], axis=0).astype("float32"),
                "actions": np.stack([b[1] for b in batch], axis=0).astype("float32"),
                "rewards": np.stack([b[2] for b in batch], axis=0).astype("float32"),
                "next_observations": np.stack([b[3] for b in batch], axis=0).astype("float32"),
                "terminals": np.stack([b[4] for b in batch], axis=0).astype("float32"),
            }
            batch_t = {k: torch.from_numpy(v).to(device) for k, v in batch_np.items()}
            learner.update(batch_t, pref_batch=None)  # no pref online

    # Final eval
    total = 0.0
    for _ in range(10):
        obs, _ = env.reset()
        done = False
        ep_ret = 0.0
        while not done:
            obs_t = torch.from_numpy(obs).float().to(device).unsqueeze(0)
            with torch.no_grad():
                act = learner.policy.act(obs_t, deterministic=True, clamp=(-1.0, 1.0)).cpu().numpy()[0]
            obs, rew, term, trunc, _ = env.step(act)
            done = term or trunc
            ep_ret += rew
        total += ep_ret
    avg_ret = total / 10
    score = identity_score(args.env, avg_ret)
    out = {"avg_return": float(avg_ret), "d4rl_score": float(score)}
    out_path = Path(args.ckpt).with_suffix(".finetune.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
