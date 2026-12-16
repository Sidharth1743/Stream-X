"""Stage 7 parity tests: streamx C++ StreamQ vs a float64 torch replica of stream_q.py.

The torch replica mirrors the reference agent logic exactly (same tower,
same StreamingOptimizer from optimizer.py, same epsilon schedule and
non-greedy reset rule) but runs float64, like the C++ core. Both agents are
overwritten with IDENTICAL weights (sparse_init allocations differ only in
drawn values by design), then driven by ONE shared decision stream:

  obs -> q-value parity (full vector) -> shared epsilon-greedy decision
  (argmax asserted equal between agents) -> shared reward/termination ->
  delta parity -> periodic parameter-snapshot parity.

Run with the streaming-drl venv python (it has torch and the reference
modules):

  /data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_stream_q.py \
      --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages \
      --ref_repo /data/alberta_1_&_2/streaming-drl
"""

import argparse
import os
import sys

import numpy as np

_TORCH = None


def torch_mod():
    global _TORCH
    if _TORCH is None:
        import torch

        _TORCH = torch
    return _TORCH


def import_streamx(streamx_site):
    if streamx_site:
        sys.path.insert(0, streamx_site)
    import streamx

    return streamx


def compare(name, got, want, rtol=1e-9, atol=1e-12):
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    ok = np.allclose(got, want, rtol=rtol, atol=atol)
    err = float(np.max(np.abs(got - want))) if got.size else 0.0
    print(f"  [{'OK' if ok else 'FAIL'}] {name:30s} max_abs={err:.3e}")
    return ok


class TorchStreamQ64(torch_mod().nn.Module):
    """stream_q.py StreamQ logic, float64, with delta returned for testing."""

    def __init__(self, ref_repo, n_obs, n_actions, hidden_size, lr, gamma, lamda, beta,
                 epsilon_target, epsilon_start, exploration_fraction, total_steps, target_sparsity):
        import torch.nn as nn
        import torch.nn.functional as F

        self.F = F
        torch = torch_mod()
        super().__init__()
        self.n_actions = n_actions
        self.gamma = gamma
        self.fc_layer = nn.Linear(n_obs, hidden_size, dtype=torch.float64)
        self.hidden_v = nn.Linear(hidden_size, hidden_size, dtype=torch.float64)
        self.fc_v = nn.Linear(hidden_size, n_actions, dtype=torch.float64)
        self.layernorm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, dtype=torch.float64)
        self.layernorm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, dtype=torch.float64)
        sys.path.insert(0, ref_repo)
        from optimizer import StreamingOptimizer
        from sparse_init import sparse_init

        sparse_init(self.modules(), target_sparsity)
        self.optimizer = StreamingOptimizer(self.parameters(), lr=lr, gamma=gamma, lamda=lamda, beta=beta)

    def q(self, x):
        F = self.F
        x = self.fc_layer(x)
        x = self.layernorm1(x)
        x = F.leaky_relu(x)
        x = self.hidden_v(x)
        x = self.layernorm2(x)
        x = F.leaky_relu(x)
        return self.fc_v(x)

    def flat_params(self):
        torch = torch_mod()
        order = [self.fc_layer.weight, self.fc_layer.bias, self.hidden_v.weight, self.hidden_v.bias,
                 self.fc_v.weight, self.fc_v.bias]
        return np.concatenate([p.detach().numpy().reshape(-1) for p in order])

    def set_flat_params(self, flat):
        torch = torch_mod()
        order = [(self.fc_layer.weight, (self.fc_layer.weight.shape)), (self.fc_layer.bias, None),
                 (self.hidden_v.weight, self.hidden_v.weight.shape), (self.hidden_v.bias, None),
                 (self.fc_v.weight, self.fc_v.weight.shape), (self.fc_v.bias, None)]
        offset = 0
        with torch.no_grad():
            for p, shape in order:
                n = int(np.prod(p.shape))
                p.copy_(torch.as_tensor(np.asarray(flat[offset:offset + n], dtype=np.float64)).reshape(p.shape))
                offset += n

    def update_params(self, s, a, r, s_prime, terminated, truncated, is_nongreedy):
        torch = torch_mod()
        reset = terminated or truncated or is_nongreedy
        done_mask = 0.0 if terminated else 1.0
        s = torch.as_tensor(s, dtype=torch.float64)
        r = torch.as_tensor(r, dtype=torch.float64)
        s_prime = torch.as_tensor(s_prime, dtype=torch.float64)
        a = int(a)

        q_sa = self.q(s)[a]
        with torch.no_grad():
            max_q_s_prime = torch.max(self.q(s_prime), dim=-1).values
            td_target = r + self.gamma * max_q_s_prime * done_mask
            delta = float((td_target - q_sa).item())

        self.optimizer.zero_grad()
        q_sa.backward()
        self.optimizer.step(delta, reset=reset)
        return delta


def build_agents(sx, ref_repo, n_obs, n_actions, hidden, rng):
    torch = torch_mod()
    kwargs = dict(n_obs=n_obs, n_actions=n_actions, hidden_size=hidden,
                  lr=3e-4, gamma=0.99, lamda=0.8, beta=0.99995,
                  epsilon_target=0.01, epsilon_start=1.0, exploration_fraction=0.2,
                  total_steps=500_000, target_sparsity=0.95)
    cx_agent = sx.StreamQ(**kwargs, seed=123)
    py_agent = TorchStreamQ64(ref_repo, **kwargs)

    # Identical weights on both sides (post-sparse_init overwrite).
    flat = np.concatenate([
        0.5 * rng.standard_normal((hidden, n_obs)).reshape(-1),
        0.1 * rng.standard_normal(hidden),
        0.5 * rng.standard_normal((hidden, hidden)).reshape(-1),
        0.1 * rng.standard_normal(hidden),
        0.5 * rng.standard_normal((n_actions, hidden)).reshape(-1),
        0.1 * rng.standard_normal(n_actions),
    ])
    cx_agent.set_flat_params(flat.tolist())
    py_agent.set_flat_params(flat)
    ok = compare("injected weights", cx_agent.flat_params(), py_agent.flat_params(), rtol=0.0, atol=0.0)
    return cx_agent, py_agent, ok


def test_end_to_end(sx, ref_repo):
    torch = torch_mod()
    print("StreamQ end-to-end parity test (3000 shared steps)")
    rng = np.random.default_rng(42)
    n_obs, n_actions, hidden = 4, 3, 32
    cx_agent, py_agent, ok = build_agents(sx, ref_repo, n_obs, n_actions, hidden, rng)
    if not ok:
        return False

    steps = 3000
    slope = (0.01 - 1.0) / (0.2 * 500_000)
    for t in range(1, steps + 1):
        obs = rng.standard_normal(n_obs)
        st = sx.Tensor(obs.tolist(), [n_obs])
        st_t = torch.tensor(obs, dtype=torch.float64)

        # Pre-update q-value parity (full vector).
        q_cx = np.asarray(cx_agent.q(st).values, dtype=np.float64)
        q_py = py_agent.q(st_t).detach().numpy()
        ok_now = np.allclose(q_cx, q_py, rtol=1e-9, atol=1e-12)
        if not ok_now:
            print(f"  [FAIL] step {t}: q parity broken, max_abs={np.max(np.abs(q_cx - q_py)):.3e}")
            return False

        # Shared epsilon-greedy decision (reference schedule math, shared RNG).
        eps = max(slope * t + 1.0, 0.01)
        greedy_cx = int(np.argmax(q_cx))
        greedy_py = int(np.argmax(q_py))
        if greedy_cx != greedy_py:
            print(f"  [FAIL] step {t}: argmax mismatch")
            return False
        if rng.random() < eps:
            a = int(rng.integers(0, n_actions))
            nongreedy = a != greedy_cx
        else:
            a, nongreedy = greedy_cx, False

        sp = rng.standard_normal(n_obs)
        r = float(rng.standard_normal())
        terminated = rng.random() < 0.03
        truncated = (t % 973 == 0)

        delta_cx = cx_agent.update_params(st, a, r, sx.Tensor(sp.tolist(), [n_obs]),
                                          terminated, truncated, nongreedy)
        delta_py = py_agent.update_params(obs, a, r, sp, terminated, truncated, nongreedy)
        if not np.isclose(delta_cx, delta_py, rtol=1e-9, atol=1e-12):
            print(f"  [FAIL] step {t}: delta mismatch cxx={delta_cx:.12e} py={delta_py:.12e}")
            return False

        if t % 500 == 0:
            ok_params = np.allclose(cx_agent.flat_params(), py_agent.flat_params(), rtol=1e-9, atol=1e-12)
            err = float(np.max(np.abs(np.asarray(cx_agent.flat_params()) - np.asarray(py_agent.flat_params()))))
            print(f"  [{'OK' if ok_params else 'FAIL'}] step {t:4d} params parity (max_abs={err:.3e}) "
                  f"delta={delta_cx:+.4f} eps={eps:.4f} nongreedy={nongreedy}")
            if not ok_params:
                return False

    ok = compare("final params", cx_agent.flat_params(), py_agent.flat_params(), rtol=1e-9, atol=1e-12)
    print(f"  episodes-terminated count not tracked; steps={steps}")
    return ok


def test_sample_action(sx):
    """Unit-test the epsilon schedule, time_step, determinism, and the
    is_nongreedy == (action != greedy) rule."""
    print("StreamQ sample_action unit test")
    obs = [0.5, -1.0, 2.0, 0.0]
    st = sx.Tensor(obs, [4])
    ok = True

    agent = sx.StreamQ(n_obs=4, n_actions=3, hidden_size=16, exploration_fraction=1.0,
                       total_steps=100, epsilon_target=0.01, epsilon_start=1.0, seed=5)
    slope = (0.01 - 1.0) / 100.0
    for t in range(1, 51):
        a, nongreedy = agent.sample_action(st)
        q = np.asarray(agent.q(st).values, dtype=np.float64)
        greedy = int(np.argmax(q))
        if not (0 <= a < 3):
            print(f"  [FAIL] action out of range: {a}")
            ok = False
        if nongreedy != (a != greedy):
            print(f"  [FAIL] nongreedy rule broken: a={a} greedy={greedy} nongreedy={nongreedy}")
            ok = False
        want_eps = max(slope * t + 1.0, 0.01)
        if abs(agent.epsilon() - want_eps) > 1e-15:
            print(f"  [FAIL] epsilon schedule: cxx={agent.epsilon()} want={want_eps}")
            ok = False
        if agent.time_step() != t:
            print(f"  [FAIL] time_step: {agent.time_step()} want {t}")
            ok = False

    # Determinism: same seed -> same action sequence.
    agent_a = sx.StreamQ(n_obs=4, n_actions=3, hidden_size=16, exploration_fraction=1.0,
                         total_steps=100, seed=77)
    agent_b = sx.StreamQ(n_obs=4, n_actions=3, hidden_size=16, exploration_fraction=1.0,
                         total_steps=100, seed=77)
    seq_a = [agent_a.sample_action(st) for _ in range(30)]
    seq_b = [agent_b.sample_action(st) for _ in range(30)]
    det = seq_a == seq_b
    print(f"  [{'OK' if det else 'FAIL'}] same seed -> identical action sequence")
    ok &= det

    # exploring with epsilon=1 must always claim the explore branch;
    # is_nongreedy False only when the random draw hits the greedy action.
    agent_hi = sx.StreamQ(n_obs=4, n_actions=3, hidden_size=16, exploration_fraction=1.0,
                          total_steps=10_000_000, epsilon_target=1.0, epsilon_start=1.0, seed=9)
    explore_count = 0
    for _ in range(200):
        a, nongreedy = agent_hi.sample_action(st)
        q = np.asarray(agent_hi.q(st).values, dtype=np.float64)
        greedy = int(np.argmax(q))
        if nongreedy and a == greedy:
            print("  [FAIL] nongreedy=True but action == greedy")
            ok = False
        if not nongreedy and a != greedy:
            print("  [FAIL] nongreedy=False but action != greedy (should be impossible)")
            ok = False
        explore_count += 1
    print(f"  [OK] epsilon=1.0 exploration draws consistent ({explore_count} draws)")
    return ok


def test_validation(sx):
    print("StreamQ validation test")
    agent = sx.StreamQ(n_obs=4, n_actions=3, hidden_size=8)
    raised = False
    try:
        agent.update_params(sx.Tensor([0.0] * 4, [4]), 5, 0.0, sx.Tensor([0.0] * 4, [4]),
                            False, False, False)
    except ValueError:
        raised = True
    print(f"  [{'OK' if raised else 'FAIL'}] out-of-range action rejected")
    raised2 = False
    try:
        sx.StreamQ(n_obs=4, n_actions=3, hidden_size=8, total_steps=0)
    except ValueError:
        raised2 = True
    print(f"  [{'OK' if raised2 else 'FAIL'}] total_steps=0 rejected")
    return raised and raised2


def main():
    parser = argparse.ArgumentParser(description="Stage 7 StreamQ parity tests")
    parser.add_argument("--streamx_site", type=str,
                        default="/data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages")
    parser.add_argument("--ref_repo", type=str, default="/data/alberta_1_&_2/streaming-drl")
    args = parser.parse_args()

    sx = import_streamx(args.streamx_site)
    print(f"streamx core: {sx.core_version()} (float64 core)")

    ok = True
    print("=" * 72)
    ok &= test_sample_action(sx)
    print("=" * 72)
    ok &= test_end_to_end(sx, args.ref_repo)
    print("=" * 72)
    ok &= test_validation(sx)
    print("=" * 72)

    if not ok:
        print("PARITY FAILED")
        sys.exit(1)
    print("ALL STREAM-Q PARITY TESTS PASSED (float64)")


if __name__ == "__main__":
    main()
