from typing import Dict

import numpy as np


def make_env(env_id: str):
    import gymnasium as gym

    env = gym.make(env_id)
    return env


def load_minari_dataset(dataset_id: str) -> Dict[str, np.ndarray]:
    import minari

    ds = minari.load_dataset(dataset_id)
    obs = []
    actions = []
    rewards = []
    next_obs = []
    dones = []
    for ep in ds.iterate_episodes():
        T = len(ep.rewards)
        for t in range(T):
            obs.append(ep.observations[t])
            actions.append(ep.actions[t])
            rewards.append(ep.rewards[t])
            next_obs.append(ep.observations[t + 1])
            dones.append(bool(ep.terminations[t] or ep.truncations[t]))
    data = {
        "observations": np.asarray(obs, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
        "next_observations": np.asarray(next_obs, dtype=np.float32),
        "terminals": np.asarray(dones, dtype=np.float32).reshape(-1, 1),
    }
    return data


def identity_score(_: str, returns: float) -> float:
    # Placeholder for normalized score; with Minari-only we report raw returns.
    return float(returns)


def collect_random_dataset(env_id: str, n_transitions: int) -> Dict[str, np.ndarray]:
    import gymnasium as gym

    env = gym.make(env_id)
    obs, _ = env.reset()
    obs_list = []
    act_list = []
    rew_list = []
    next_list = []
    done_list = []
    low = env.action_space.low
    high = env.action_space.high
    for _ in range(n_transitions):
        act = np.random.uniform(low, high).astype(np.float32)
        nobs, rew, term, trunc, _ = env.step(act)
        done = term or trunc
        obs_list.append(obs.astype(np.float32))
        act_list.append(act)
        rew_list.append(np.array([rew], dtype=np.float32))
        next_list.append(nobs.astype(np.float32))
        done_list.append(np.array([done], dtype=np.float32))
        obs = nobs
        if done:
            obs, _ = env.reset()
    return {
        "observations": np.asarray(obs_list, dtype=np.float32),
        "actions": np.asarray(act_list, dtype=np.float32),
        "rewards": np.asarray(rew_list, dtype=np.float32),
        "next_observations": np.asarray(next_list, dtype=np.float32),
        "terminals": np.asarray(done_list, dtype=np.float32),
    }
