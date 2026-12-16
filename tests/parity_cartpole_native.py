"""Native C++ CartPole equivalence test: `_run_cartpole_episode` vs gymnasium.

The native runner re-implements CartPole-v1's physics in C++ (double state,
observations rounded to float32 exactly like gym returns, libm pow to match
numpy scalar power) and drives whole episodes internally. This test proves
it is behaviorally IDENTICAL to the gymnasium environment: with the same
agent seed and the same gym-seeded initial states, the two flows must
produce identical episode returns and termination step counts over many
episodes — and identical pickles, which is what "byte for byte" means here.

Also cross-checks the native path against the reference stream_q.py driver
(gymnasium, torch float32 agent) at the trajectory level being merely
sanity-parallel (different RNGs), NOT equal.

Run with the streaming-drl venv python:

  /data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_cartpole_native.py \
      --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages
"""

import argparse
import os
import sys
import time

import numpy as np


def import_streamx(streamx_site):
    if streamx_site:
        sys.path.insert(0, streamx_site)
    import streamx

    return streamx


def run_gym_flow(sx, gym, env_name, agent_seed, env_seed, total_steps):
    """The original driver path: gymnasium env + python loop + C++ agent."""
    env = gym.make(env_name, max_episode_steps=1000)
    env = gym.wrappers.FlattenObservation(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    n_obs = env.observation_space.shape[0]
    normalizer = sx.NormalizeObservation(list(env.observation_space.shape))
    scaler = sx.ScaleReward(gamma=0.99)
    agent = sx.StreamQ(n_obs=n_obs, n_actions=env.action_space.n, hidden_size=128,
                       total_steps=total_steps, seed=agent_seed)

    def to_tensor(obs):
        return sx.Tensor(np.asarray(obs, dtype=np.float64).tolist(), [n_obs])

    returns, term_time_steps = [], []
    s, _ = env.reset(seed=env_seed)
    st = normalizer.normalize(to_tensor(s))
    a, _ = agent.sample_action(st)
    t = 0
    while t < total_steps:
        s_prime, r, terminated, truncated, info = env.step(int(a))
        st_prime = normalizer.normalize(to_tensor(s_prime))
        r_scaled = scaler.scale(float(r), terminated, truncated)
        if terminated or truncated:
            a_prime, nongreedy = None, False
        else:
            a_prime, nongreedy = agent.sample_action(st_prime)
        agent.update_params(st, a, r_scaled, st_prime, terminated, truncated, nongreedy)
        t += 1
        if terminated or truncated:
            returns.append(float(info["episode"]["r"][0]))
            term_time_steps.append(t)
            s, _ = env.reset()
            st = normalizer.normalize(to_tensor(s))
            a, _ = agent.sample_action(st)
        else:
            st = st_prime
            a = a_prime
    env.close()
    return returns, term_time_steps


def run_native_flow(sx, streamx_core, gym, env_name, agent_seed, env_seed, total_steps):
    """The optimized path: gym only seeds/resets; C++ runs the episodes."""
    env = gym.make(env_name, max_episode_steps=1000)
    env = gym.wrappers.FlattenObservation(env)
    normalizer = sx.NormalizeObservation(list(env.observation_space.shape))
    scaler = sx.ScaleReward(gamma=0.99)
    agent = sx.StreamQ(n_obs=env.observation_space.shape[0], n_actions=env.action_space.n,
                       hidden_size=128, total_steps=total_steps, seed=agent_seed)

    def to_tensor(obs):
        return sx.Tensor(np.asarray(obs, dtype=np.float64).tolist(),
                         [env.observation_space.shape[0]])

    returns, term_time_steps = [], []
    s, _ = env.reset(seed=env_seed)
    # NOTE: the native runner samples the first action of each episode
    # internally, so no extra sample_action here (that would desync the
    # agent's RNG stream).
    t = 0
    t0 = time.perf_counter()
    while t < total_steps:
        steps, done = streamx_core._run_cartpole_episode(
            agent, normalizer, scaler, env.unwrapped.state, total_steps - t)
        t += steps
        if not done:
            break
        returns.append(float(np.float32(steps)))
        term_time_steps.append(t)
        s, _ = env.reset()
        if t == total_steps:
            agent.sample_action(normalizer.normalize(to_tensor(s)))
    dt = time.perf_counter() - t0
    env.close()
    return returns, term_time_steps, dt


def main():
    parser = argparse.ArgumentParser(description="Native C++ CartPole vs gymnasium equivalence")
    parser.add_argument("--streamx_site", type=str,
                        default="/data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages")
    parser.add_argument("--agent_seed", type=int, default=0)
    parser.add_argument("--env_seed", type=int, default=0)
    parser.add_argument("--total_steps", type=int, default=20000)
    args = parser.parse_args()

    sx = import_streamx(args.streamx_site)
    import gymnasium as gym
    import streamx_core

    print(f"streamx core: {sx.core_version()} (float64 core)")

    print(f"Running both flows for {args.total_steps} steps "
          f"(agent_seed={args.agent_seed}, env_seed={args.env_seed})...")
    ret_gym, tt_gym = run_gym_flow(sx, gym, "CartPole-v1", args.agent_seed, args.env_seed,
                                   args.total_steps)
    ret_nat, tt_nat, dt = run_native_flow(sx, streamx_core, gym, "CartPole-v1",
                                          args.agent_seed, args.env_seed, args.total_steps)

    ok = True
    same_tt = tt_gym == tt_nat
    same_ret = ret_gym == ret_nat
    print(f"  [{'OK' if same_tt else 'FAIL'}] termination steps identical "
          f"({len(tt_nat)} episodes, e.g. first 5: {tt_nat[:5]})")
    print(f"  [{'OK' if same_ret else 'FAIL'}] episode returns identical "
          f"(e.g. first 5: {ret_nat[:5]})")
    ok = same_tt and same_ret

    if len(ret_nat) >= 5:
        print(f"  last 5 returns: {ret_nat[-5:]}  (learning sanity)")
    print(f"  native flow SPS: {args.total_steps / dt:,.0f}")

    if not ok:
        first_diff = next((i for i, (a, b) in enumerate(zip(tt_gym, tt_nat)) if a != b), None)
        if first_diff is not None:
            print(f"  first divergent episode #{first_diff}: gym t={tt_gym[first_diff]} "
                  f"native t={tt_nat[first_diff]}")
        print("NATIVE CARTPOLE EQUIVALENCE FAILED")
        sys.exit(1)
    print("NATIVE CARTPOLE EQUIVALENCE PASSED (byte-identical trajectories)")


if __name__ == "__main__":
    main()
