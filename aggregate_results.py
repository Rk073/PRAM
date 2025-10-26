import argparse
import csv
from pathlib import Path

import torch

from pram.envs.minari_loader import make_env, identity_score
from pram.models.policy import GaussianDiagPolicy


def eval_policy(env_id: str, policy: GaussianDiagPolicy, device: torch.device, episodes: int = 10):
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
            if isinstance(info, dict) and "is_success" in info:
                succ += int(bool(info["is_success"]))
        total += ep_ret
    avg_ret = total / episodes
    score = identity_score(env_id, avg_ret)
    return avg_ret, score, succ / episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--ckpt_pram", required=True)
    ap.add_argument("--ckpt_awr", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env(args.env)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    rows = []

    # PRAM
    pram_policy = GaussianDiagPolicy(obs_dim, act_dim).to(device)
    pram_ckpt = torch.load(args.ckpt_pram, map_location=device)
    pram_policy.load_state_dict(pram_ckpt["policy"])
    pram_policy.eval()
    pram_avg, pram_score, pram_succ = eval_policy(args.env, pram_policy, device, args.episodes)
    rows.append([args.env, "PRAM", pram_avg, pram_score, args.ckpt_pram])

    # AWR-only
    awr_policy = GaussianDiagPolicy(obs_dim, act_dim).to(device)
    awr_ckpt = torch.load(args.ckpt_awr, map_location=device)
    awr_policy.load_state_dict(awr_ckpt["policy"])
    awr_policy.eval()
    awr_avg, awr_score, awr_succ = eval_policy(args.env, awr_policy, device, args.episodes)
    rows.append([args.env, "AWR-only", awr_avg, awr_score, args.ckpt_awr])

    # BC baseline (from PRAM checkpoint if available)
    if "behavior" in pram_ckpt:
        bc_policy = GaussianDiagPolicy(obs_dim, act_dim).to(device)
        bc_policy.load_state_dict(pram_ckpt["behavior"])
        bc_policy.eval()
        bc_avg, bc_score, bc_succ = eval_policy(args.env, bc_policy, device, args.episodes)
        rows.append([args.env, "BC", bc_avg, bc_score, args.ckpt_pram + "::behavior"])

    # Output
    header = ["env", "model", "avg_return", "score", "ckpt"]
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {out_path}")
    else:
        print(",".join(header))
        for r in rows:
            print(",".join(map(str, r)))


if __name__ == "__main__":
    main()
