import argparse
import os
from typing import Dict, Tuple

import numpy as np
import torch

from pram.envs.minari_loader import load_minari_dataset


def segment_windows(
    obs: np.ndarray,
    acts: np.ndarray,
    rews: np.ndarray,
    dones: np.ndarray,
    H: int,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = len(obs)
    windows_states = []  # (num_windows, H, obs_dim)
    windows_actions = []  # (num_windows, H, act_dim)
    returns = []  # (num_windows,)
    starts = []  # start indices
    for t in range(N - H):
        # stop window at episode end
        if dones[t : t + H - 1].any():
            continue
        windows_states.append(obs[t : t + H])
        windows_actions.append(acts[t : t + H])
        G = 0.0
        for k in range(H):
            G += (gamma ** k) * float(rews[t + k])
        returns.append(G)
        starts.append(t)
    return (
        np.asarray(windows_states, dtype=np.float32),
        np.asarray(windows_actions, dtype=np.float32),
        np.asarray(returns, dtype=np.float32),
        np.asarray(starts, dtype=np.int64),
    )


def build_pairs(
    states: np.ndarray,
    actions: np.ndarray,
    returns: np.ndarray,
    starts: np.ndarray,
    num_pairs: int,
    margin: float,
) -> Dict[str, torch.Tensor]:
    # Cosine NN over first state of window; approximate by sampling K candidates
    rng = np.random.default_rng(0)
    X = states[:, 0]  # (M, obs_dim)
    norm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    Xn = X / norm
    M = X.shape[0]

    idx_w = []
    idx_l = []
    for _ in range(num_pairs * 2):  # oversample to account for margin drops
        i = rng.integers(0, M)
        # sample K candidates and pick the highest cosine
        K = 16
        cand = rng.integers(0, M, size=K)
        sims = Xn[i : i + 1] @ Xn[cand].T
        j = cand[int(np.argmax(sims))]
        if i == j:
            continue
        ri, rj = returns[i], returns[j]
        if abs(ri - rj) < margin:
            continue
        if ri > rj:
            idx_w.append(i)
            idx_l.append(j)
        else:
            idx_w.append(j)
            idx_l.append(i)
        if len(idx_w) >= num_pairs:
            break

    idx_w = np.asarray(idx_w, dtype=np.int64)
    idx_l = np.asarray(idx_l, dtype=np.int64)

    out = {
        "x_states": torch.from_numpy(states[idx_w]),
        "y_w_actions": torch.from_numpy(actions[idx_w]),
        "y_l_actions": torch.from_numpy(actions[idx_l]),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, dest="env_id")
    ap.add_argument("--dataset", required=False, dest="dataset_id")
    ap.add_argument("--H", type=int, default=10)
    ap.add_argument("--pairs", type=int, default=1000000)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    # For Minari datasets, allow explicit dataset_id, else use env as dataset key
    dataset_id = getattr(args, "dataset_id", None) or args.env_id
    data = load_minari_dataset(dataset_id)
    states, acts, rews, next_states, dones = (
        data["observations"],
        data["actions"],
        data["rewards"],
        data["next_observations"],
        data["terminals"],
    )
    ws, wa, ret, starts = segment_windows(states, acts, rews, dones, args.H, args.gamma)
    pairs = build_pairs(ws, wa, ret, starts, args.pairs, args.margin)

    out_path = args.out
    if out_path is None:
        os.makedirs("data/prefs", exist_ok=True)
        out_path = f"data/prefs/{args.env_id}_H{args.H}_pairs{args.pairs}.pt"
    torch.save(pairs, out_path)
    print(f"Saved {len(pairs['x_states'])} preference pairs to {out_path}")


if __name__ == "__main__":
    main()
