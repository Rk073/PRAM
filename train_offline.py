import argparse
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from pram.envs.minari_loader import load_minari_dataset, make_env, identity_score, collect_random_dataset
from pram.utils.behavior_bc import BehaviorCloner, BCConfig
from pram.algo.pram import PRAMLearner, PRAMConfig


def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_torch_dataset(np_data: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v) for k, v in np_data.items()}


def build_replay_indices(N: int, batch_size: int):
    idx = np.arange(N)
    while True:
        np.random.shuffle(idx)
        for i in range(0, N, batch_size):
            yield idx[i : i + batch_size]


def evaluate_policy(env_id: str, policy, device: torch.device, episodes: int = 10) -> Dict[str, float]:
    env = make_env(env_id)
    low = env.action_space.low
    high = env.action_space.high
    total = 0.0
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        ep_ret = 0.0
        while not done:
            obs_t = torch.from_numpy(obs).float().to(device).unsqueeze(0)
            with torch.no_grad():
                act = policy.act(obs_t, deterministic=True, clamp=(float(low.min()), float(high.max()))).cpu().numpy()[0]
            obs, rew, term, trunc, _ = env.step(act)
            done = term or trunc
            ep_ret += rew
        total += ep_ret
    avg_ret = total / episodes
    score = identity_score(env_id, avg_ret)
    return {"avg_return": float(avg_ret), "score": float(score)}


def load_yaml(path: str) -> Dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, dest="env_id")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", type=str, default=None, help="Minari dataset id (defaults to env id)")
    ap.add_argument("--max_transitions", type=int, default=0, help="Subsample transitions for quick runs")
    ap.add_argument("--config", type=str, default=None)
    args = ap.parse_args()

    # Load config
    cfg_path = (
        args.config
        if args.config
        else os.path.join("pram", "configs", f"{args.env_id}.yaml")
    )
    cfg = load_yaml(cfg_path)

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(args.seed)

    # Load dataset (Minari)
    dataset_id = args.dataset or cfg.get("dataset_id", args.env_id)
    try:
        np_data = load_minari_dataset(dataset_id)
    except Exception as e:
        # Fallback: collect a small random dataset from the env if Minari dataset isn't available
        print(f"Minari dataset load failed ({e}); collecting random dataset for smoke test.")
        max_trans_cfg = int(cfg.get("max_transitions", 10000))
        np_data = collect_random_dataset(args.env_id, n_transitions=max_trans_cfg)
    max_trans_cfg = int(cfg.get("max_transitions", 0))
    max_trans = args.max_transitions if args.max_transitions > 0 else max_trans_cfg
    if max_trans and max_trans > 0:
        # uniform subsample for a quick small dataset run
        Nall = np_data["observations"].shape[0]
        sel = np.random.choice(Nall, size=min(max_trans, Nall), replace=False)
        np_data = {k: v[sel] for k, v in np_data.items()}
    dataset = to_torch_dataset(np_data)

    obs_dim = dataset["observations"].shape[-1]
    act_dim = dataset["actions"].shape[-1]

    # Behavior cloning fit for πβ
    bc_epochs = 20
    bc_batch = cfg["batch_size"]
    bc = BehaviorCloner(obs_dim, act_dim, device, cfg["hidden_dim"], cfg["hidden_layers"])
    bc.fit(dataset, BCConfig(lr=float(cfg["lr"]), epochs=int(bc_epochs), batch_size=int(bc_batch)))
    behavior_pi = bc.policy

    # Prepare PRAM
    target_entropy = cfg["target_entropy_scale"] * float(act_dim)
    pram_cfg = PRAMConfig(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=int(cfg["hidden_dim"]),
        hidden_layers=int(cfg["hidden_layers"]),
        lr=float(cfg["lr"]),
        gamma=float(cfg["gamma"]),
        beta_awr=float(cfg["beta_awr"]),
        lambda_pref=float(cfg["lambda_pref"]),
        eta_pref=float(cfg["eta_pref"]),
        polyak=float(cfg["polyak"]),
        kl_budget=float(cfg["kl_budget"]),
        alpha_lr=float(cfg["alpha_lr"]),
        tau_lr=float(cfg["tau_lr"]),
        target_entropy=target_entropy,
        use_pref=bool(cfg.get("use_pref", True)),
        use_kl=bool(cfg.get("use_kl", True)),
    )

    learner = PRAMLearner(pram_cfg, device, behavior_pi)

    # Preference dataset (optional but on by default): load if exists; otherwise skip pref term
    pref_path = cfg.get("prefs_path", None)
    pref_ds = None
    if pref_path and isinstance(pref_path, str) and os.path.exists(pref_path):
        pref_ds = torch.load(pref_path, map_location=device)

    B = cfg["batch_size"]
    Bp = cfg["pref_batch_size"]
    N = dataset["observations"].shape[0]
    batch_iter = build_replay_indices(N, B)

    # Logging
    run_dir = Path(cfg["run_dir"]) / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(run_dir)
    best_score = -1e9
    best_ckpt = run_dir / "best.pt"

    total_updates = cfg["total_updates"]
    eval_every = cfg["eval_every"]
    save_every = cfg["save_every"]

    # Training loop
    obs_np = {k: v.numpy() for k, v in dataset.items()}
    for step in range(1, total_updates + 1):
        idx = next(batch_iter)
        batch = {k: torch.from_numpy(obs_np[k][idx]).to(device) for k in obs_np}

        pref_batch = None
        if pref_ds is not None:
            # random slice
            M = pref_ds["x_states"].shape[0]
            sel = np.random.randint(0, M, size=Bp)
            pref_batch = {
                "x_states": pref_ds["x_states"][sel],
                "y_w_actions": pref_ds["y_w_actions"][sel],
                "y_l_actions": pref_ds["y_l_actions"][sel],
            }

        metrics = learner.update(batch, pref_batch)
        if step % 100 == 0:
            for k, v in metrics.items():
                writer.add_scalar(f"train/{k}", v, step)

        if step % eval_every == 0:
            eval_stats = evaluate_policy(args.env_id, learner.policy, device, episodes=10)
            writer.add_scalar("eval/avg_return", eval_stats["avg_return"], step)
            writer.add_scalar("eval/score", eval_stats["score"], step)
            # also log behavior cloning baseline
            bc_stats = evaluate_policy(args.env_id, behavior_pi, device, episodes=10)
            writer.add_scalar("eval_bc/avg_return", bc_stats["avg_return"], step)
            writer.add_scalar("eval_bc/score", bc_stats["score"], step)
            # track KL to behavior on dataset states
            with torch.no_grad():
                obs_sample = dataset["observations"][
                    torch.randint(0, N, (min(4096, N),))
                ].to(device)
                mu_pi, std_pi = learner.policy.forward(obs_sample)
                mu_b, std_b = learner.behavior.forward(obs_sample)
                from pram.algo.pram import kl_diag_gaussians

                kl_est = kl_diag_gaussians(mu_pi, std_pi, mu_b, std_b).mean().item()
                ent_est = learner.policy.entropy(obs_sample).mean().item()
            writer.add_scalar("eval/kl_behavior", kl_est, step)
            writer.add_scalar("eval/entropy", ent_est, step)

            # Save best
            if eval_stats["score"] > best_score:
                best_score = eval_stats["score"]
                torch.save({
                    "policy": learner.policy.state_dict(),
                    "q": learner.q.state_dict(),
                    "v": learner.v.state_dict(),
                    "alpha": learner.alpha,
                    "tau": learner.tau,
                    "config": cfg,
                    "behavior": behavior_pi.state_dict(),
                }, best_ckpt)

        if step % save_every == 0:
            ckpt_path = run_dir / f"step_{step}.pt"
            torch.save({
                "policy": learner.policy.state_dict(),
                "q": learner.q.state_dict(),
                "v": learner.v.state_dict(),
                "alpha": learner.alpha,
                "tau": learner.tau,
                "config": cfg,
                "behavior": behavior_pi.state_dict(),
            }, ckpt_path)

    writer.close()
    print(json.dumps({"best_score": best_score, "best_ckpt": str(best_ckpt)}))


if __name__ == "__main__":
    main()
