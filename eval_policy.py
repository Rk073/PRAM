import argparse
import json
import os
from pathlib import Path

import torch

from pram.envs.minari_loader import make_env, identity_score
from pram.models.policy import GaussianDiagPolicy


def evaluate(env_id: str, policy: GaussianDiagPolicy, device: torch.device, episodes: int = 10):
    env = make_env(env_id)
    low = env.action_space.low
    high = env.action_space.high
    total = 0.0
    succ = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        ep_ret = 0.0
        while not done:
            obs_t = torch.from_numpy(obs).float().to(device).unsqueeze(0)
            with torch.no_grad():
                act = policy.act(obs_t, deterministic=True, clamp=(float(low.min()), float(high.max()))).cpu().numpy()[0]
            obs, rew, term, trunc, info = env.step(act)
            done = term or trunc
            ep_ret += rew
            if "is_success" in info:
                succ += int(bool(info["is_success"]))
        total += ep_ret
    avg_ret = total / episodes
    d4rl_score = identity_score(env_id, avg_ret)
    return {
        "avg_return": float(avg_ret),
        "d4rl_score": float(d4rl_score),
        "success_rate": float(succ) / float(episodes),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Infer dims by loading env
    env = make_env(args.env)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    policy = GaussianDiagPolicy(obs_dim, act_dim).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    stats = evaluate(args.env, policy, device, episodes=10)
    out_path = Path(args.ckpt).with_suffix(".eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
