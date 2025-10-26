import argparse
import minari
import gymnasium as gym
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="Pendulum-v1")
    ap.add_argument("--name", default="pendulum-v1-random-10k")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--steps-per-episode", type=int, default=100)
    args = ap.parse_args()

    env = gym.make(args.env)
    # Use generic DataCollector API
    collector = minari.DataCollector(env)

    for _ in range(args.episodes):
        obs, _ = collector.reset()
        done = False
        steps = 0
        while not done and steps < args.steps_per_episode:
            # random uniform action within bounds
            low = collector.action_space.low
            high = collector.action_space.high
            act = np.random.uniform(low, high)
            obs, rew, term, trunc, info = collector.step(act)
            done = term or trunc
            steps += 1

    ds = minari.create_dataset_from_collector(dataset_id=args.name, collector=collector)
    print(f"Created Minari dataset: {ds.dataset_id}")


if __name__ == "__main__":
    main()
