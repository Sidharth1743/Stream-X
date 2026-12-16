"""Stream-Q (streamx C++ core) on CartPole — mirrors stream_q.py's main loop.

Run with the streaming-drl venv python (it has gymnasium); the compiled
streamx module is loaded from the streamx venv's site-packages:

  /data/alberta_1_&_2/streaming-drl/.venv/bin/python examples/run_stream_q_cartpole.py \
      --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages \
      --total_steps 5000
"""

import argparse
import os
import sys
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Stream-Q (C++ core) on CartPole")
    parser.add_argument("--streamx_site", type=str,
                        default="/data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages")
    parser.add_argument("--env_name", type=str, default="CartPole-v1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total_steps", type=int, default=5000)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lamda", type=float, default=0.8)
    parser.add_argument("--beta", type=float, default=0.99995)
    parser.add_argument("--epsilon_target", type=float, default=0.01)
    parser.add_argument("--epsilon_start", type=float, default=1.0)
    parser.add_argument("--exploration_fraction", type=float, default=0.2)
    parser.add_argument("--sparsity", type=float, default=0.95)
    parser.add_argument("--agent_seed", type=int, default=0)
    args = parser.parse_args()

    sys.path.insert(0, args.streamx_site)
    import streamx as sx
    import gymnasium as gym

    env = gym.make(args.env_name, max_episode_steps=1000)
    env = gym.wrappers.FlattenObservation(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    n_obs = env.observation_space.shape[0]
    n_actions = env.action_space.n
    normalizer = sx.NormalizeObservation(list(env.observation_space.shape))
    scaler = sx.ScaleReward(gamma=args.gamma)
    agent = sx.StreamQ(n_obs=n_obs, n_actions=n_actions, hidden_size=args.hidden_size,
                       lr=args.lr, gamma=args.gamma, lamda=args.lamda, beta=args.beta,
                       epsilon_target=args.epsilon_target, epsilon_start=args.epsilon_start,
                       exploration_fraction=args.exploration_fraction,
                       total_steps=args.total_steps, target_sparsity=args.sparsity,
                       seed=args.agent_seed)

    def to_tensor(obs):
        return sx.Tensor(np.asarray(obs, dtype=np.float64).tolist(), [n_obs])

    returns = []
    s, _ = env.reset(seed=args.seed)
    st = normalizer.normalize(to_tensor(s))
    a, _ = agent.sample_action(st)
    t0 = time.perf_counter()
    for t in range(1, args.total_steps + 1):
        s_prime, r, terminated, truncated, info = env.step(int(a))
        st_prime = normalizer.normalize(to_tensor(s_prime))
        r_scaled = scaler.scale(float(r), terminated, truncated)
        if terminated or truncated:
            a_prime, nongreedy = None, False
        else:
            a_prime, nongreedy = agent.sample_action(st_prime)
        agent.update_params(st, a, r_scaled, st_prime, terminated, truncated, nongreedy)
        if terminated or truncated:
            returns.append(info["episode"]["r"][0])
            s, _ = env.reset()
            st = normalizer.normalize(to_tensor(s))
            a, _ = agent.sample_action(st)
        else:
            st = st_prime
            a = a_prime
    dt = time.perf_counter() - t0
    env.close()

    print(f"agent:        streamx C++ core (float64)")
    print(f"steps:        {args.total_steps}")
    print(f"loop time:    {dt:.3f} s")
    print(f"SPS:          {args.total_steps / dt:,.0f}")
    print(f"episodes:     {len(returns)}")
    if returns:
        print(f"return mean (last 10 eps): {np.mean(returns[-10:]):.2f}")
        print(f"last 5 episode returns:    {[float(r) for r in returns[-5:]]}")
    print(f"final epsilon: {agent.epsilon():.4f}")


if __name__ == "__main__":
    main()
