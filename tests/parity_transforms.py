"""Stage 6 parity tests: streamx C++ transforms vs obs_reward_transforms.py.

Two gates per transform:
  1. EXACT: a float64 numpy re-implementation of the reference formulas
     (identical math) — C++ must match to machine precision.
  2. LOOSE: the actual reference classes (float32 numpy internals, driven the
     same way the experiment scripts drive them, with gymnasium Box spaces) —
     must agree within float32 accumulation noise (the core is float64-only
     by project decision; formulas are identical).

Covers: SampleMeanStd, NormalizeObservation (dense, shared_axis=0 stack,
shared_axis=1), ScaleReward (with episode resets and trace checks).

Run with the streaming-drl venv python (it has gymnasium and
obs_reward_transforms.py):

  /data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_transforms.py \
      --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages \
      --ref_repo /data/alberta_1_&_2/streaming-drl
"""

import argparse
import os
import sys

import numpy as np


def import_streamx(streamx_site):
    if streamx_site:
        sys.path.insert(0, streamx_site)
    import streamx

    return streamx


def compare(name, got, want, rtol=1e-12, atol=1e-15):
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    ok = np.allclose(got, want, rtol=rtol, atol=atol)
    err = float(np.max(np.abs(got - want))) if got.size else 0.0
    print(f"  [{'OK' if ok else 'FAIL'}] {name:36s} max_abs={err:.3e}")
    return ok


# ------------------------- float64 re-implementation of the reference formulas


class RefMeanStd64:
    """obs_reward_transforms.SampleMeanStd with float64 math."""

    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.p = np.ones(shape, dtype=np.float64)
        self.count = 0

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self.count == 0:
            self.mean = x.copy()
            self.p = np.zeros_like(x)
        new_count = self.count + 1
        new_mean = self.mean + (x - self.mean) / new_count
        self.p = self.p + (x - self.mean) * (x - new_mean)
        self.var = np.asarray(1.0) if new_count < 2 else self.p / (new_count - 1)
        self.mean = new_mean
        self.count = new_count


class RefNorm64:
    """obs_reward_transforms.NormalizeObservation with float64 math."""

    def __init__(self, obs_shape, eps=1e-8, shared_axis=None):
        if shared_axis is None:
            stats_shape = tuple(obs_shape)
        else:
            stats_shape = tuple(d for i, d in enumerate(obs_shape) if i != shared_axis)
        self.ms = RefMeanStd64(stats_shape)
        self.eps = eps
        self.axis = shared_axis

    def normalize(self, obs):
        obs = np.asarray(obs, dtype=np.float64)
        if self.axis is None:
            self.ms.update(obs)
            return (obs - self.ms.mean) / np.sqrt(self.ms.var + self.eps)
        for frame in np.moveaxis(obs, self.axis, 0):
            self.ms.update(frame)
        mean = np.expand_dims(self.ms.mean, self.axis)
        var = np.expand_dims(self.ms.var, self.axis)
        return (obs - mean) / np.sqrt(var + self.eps)


class RefScale64:
    """obs_reward_transforms.ScaleReward with float64 math."""

    def __init__(self, gamma=0.99, eps=1e-8):
        self.ms = RefMeanStd64(())
        self.trace = 0.0
        self.gamma = gamma
        self.eps = eps

    def scale(self, reward, terminated=False, truncated=False):
        self.trace = self.trace * self.gamma + reward
        self.ms.update(np.asarray(self.trace, dtype=np.float64))
        scaled = reward / np.sqrt(self.ms.var + self.eps)
        if terminated or truncated:
            self.trace = 0.0
        return scaled


# ------------------------------------------------------------------- tests


def test_sample_mean_std(sx, ref_module):
    print("SampleMeanStd test (6-element stats)")
    rng = np.random.default_rng(0)
    cxx = sx.SampleMeanStd([6])
    ref = RefMeanStd64((6,))
    real = ref_module.SampleMeanStd(shape=(6,))
    ok = True
    for t in range(300):
        x = rng.standard_normal(6) * (1.0 + 0.2 * rng.random())
        cxx.update(sx.Tensor(x.tolist(), [6]))
        ref.update(x)
        real.update(x.astype(np.float32))
        if t < 3 or t % 97 == 96:
            ok &= compare(f"t={t} mean", cxx.mean().values, ref.mean)
            ok &= compare(f"t={t} var", cxx.var().values, ref.var)
    ok &= compare("count", cxx.count(), 300)
    ok &= compare("final mean vs float32 ref (loose)", cxx.mean().values, real.mean, rtol=3e-3)
    ok &= compare("final var vs float32 ref (loose)", cxx.var().values, real.var, rtol=3e-3)
    return ok


def run_normalize(sx, real_normalizer, ref_normalizer, obs_shape, shared_axis, steps=250, seed=1):
    label = f"NormalizeObservation shape={obs_shape} shared_axis={shared_axis}"
    print(f"{label} test")
    rng = np.random.default_rng(seed)
    stats_shape = tuple(obs_shape) if shared_axis < 0 else tuple(d for i, d in enumerate(obs_shape) if i != shared_axis)
    cxx = sx.NormalizeObservation(list(obs_shape), shared_axis=shared_axis)
    ok = True
    for t in range(steps):
        obs = rng.integers(0, 2, size=obs_shape).astype(np.float64) * rng.standard_normal(obs_shape)
        obs32 = obs.astype(np.float32)
        out_cxx = cxx.normalize(sx.Tensor(obs.reshape(-1).tolist(), list(obs_shape)))
        out_ref = ref_normalizer.normalize(obs)
        out_real = real_normalizer.normalize(obs32)
        ok &= compare(f"t={t} output", out_cxx.values, out_ref, rtol=1e-12, atol=1e-15) if (t < 3 or t % 97 == 96) else True
    ok &= compare("final mean", cxx.mean().values, ref_normalizer.ms.mean)
    ok &= compare("final var", cxx.var().values, ref_normalizer.ms.var)
    ok &= compare("stats count", cxx.count(), ref_normalizer.ms.count)
    ok &= compare(f"final output vs float32 ref (loose)", out_cxx.values, out_real, rtol=3e-3)
    ok &= compare(f"final mean vs float32 ref (loose)", cxx.mean().values, real_normalizer.obs_stats.mean, rtol=3e-3)
    print(f"  stats shape: cxx={tuple(cxx.mean().shape)} expected={stats_shape}")
    ok &= compare_exact_value(tuple(cxx.mean().shape), stats_shape, "stats shape")
    return ok


def compare_exact_value(got, want, name):
    ok = got == want
    print(f"  [{'OK' if ok else 'FAIL'}] {name:36s} cxx={got} py={want}")
    return ok


def test_scale_reward(sx, ref_module):
    print("ScaleReward test (random rewards, random terminations)")
    rng = np.random.default_rng(7)
    cxx = sx.ScaleReward(gamma=0.99)
    ref = RefScale64(gamma=0.99)
    real = ref_module.ScaleReward(gamma=0.99)
    ok = True
    for t in range(400):
        reward = float(rng.standard_normal() * 2.0)
        terminated = rng.random() < 0.08
        out_cx = cxx.scale(reward, terminated, False)
        out_ref = ref.scale(reward, terminated, False)
        out_real = float(real.scale(reward, terminated=terminated, truncated=False))
        if t < 3 or t % 97 == 96:
            ok &= compare(f"t={t} scaled", out_cx, out_ref)
        if terminated:
            if cxx.reward_trace() != 0.0 or ref.trace != 0.0:
                print(f"  [FAIL] t={t} trace reset: cxx={cxx.reward_trace()} ref={ref.trace}")
                ok = False
    ok &= compare("final trace", cxx.reward_trace(), ref.trace)
    ok &= compare("final mean", cxx.mean(), ref.ms.mean)
    ok &= compare("final var", cxx.var(), ref.ms.var)
    ok &= compare("count", cxx.count(), 400)
    ok &= compare("final var vs float32 ref (loose)", cxx.var(), float(real.reward_stats.var), rtol=3e-3)
    return ok


def test_validation(sx):
    print("Validation test (C++ hygiene)")
    ok = True
    raised = False
    try:
        sx.NormalizeObservation([4]).normalize(sx.Tensor([1.0, 2.0], [2]))
    except ValueError:
        raised = True
    print(f"  [{'OK' if raised else 'FAIL'}] normalize rejects wrong obs shape")
    ok &= raised

    raised = False
    try:
        sx.NormalizeObservation([4, 5], shared_axis=2)
    except ValueError:
        raised = True
    print(f"  [{'OK' if raised else 'FAIL'}] shared_axis out of range rejected")
    ok &= raised

    raised = False
    try:
        sx.SampleMeanStd([3]).update(sx.Tensor([1.0, 2.0], [2]))
    except ValueError:
        raised = True
    print(f"  [{'OK' if raised else 'FAIL'}] SampleMeanStd rejects wrong sample size")
    ok &= raised
    return ok


def main():
    parser = argparse.ArgumentParser(description="Stage 6 transform parity tests vs obs_reward_transforms.py")
    parser.add_argument("--streamx_site", type=str,
                        default="/data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages")
    parser.add_argument("--ref_repo", type=str, default="/data/alberta_1_&_2/streaming-drl")
    args = parser.parse_args()

    sx = import_streamx(args.streamx_site)
    sys.path.insert(0, args.ref_repo)
    import gymnasium as gym
    import obs_reward_transforms as ref_module

    print(f"streamx core: {sx.core_version()} (float64 core)")

    ok = True
    print("=" * 72)
    ok &= test_sample_mean_std(sx, ref_module)
    print("=" * 72)
    # Dense normalization, CartPole-like shape.
    box = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)
    ok &= run_normalize(sx, ref_module.NormalizeObservation(box), RefNorm64((4,)), (4,), shared_axis=-1, seed=11)
    print("=" * 72)
    # Atari-style frame stack: per-frame stats over the stack axis.
    box = gym.spaces.Box(low=0, high=255, shape=(4, 6, 7), dtype=np.float32)
    ok &= run_normalize(sx, ref_module.NormalizeObservation(box, shared_axis=0), RefNorm64((4, 6, 7), shared_axis=0),
                        (4, 6, 7), shared_axis=0, seed=12)
    print("=" * 72)
    # Non-leading shared axis, generic-rank support.
    box = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(3, 5), dtype=np.float32)
    ok &= run_normalize(sx, ref_module.NormalizeObservation(box, shared_axis=1), RefNorm64((3, 5), shared_axis=1),
                        (3, 5), shared_axis=1, seed=13)
    print("=" * 72)
    ok &= test_scale_reward(sx, ref_module)
    print("=" * 72)
    ok &= test_validation(sx)
    print("=" * 72)

    if not ok:
        print("PARITY FAILED")
        sys.exit(1)
    print("ALL TRANSFORM PARITY TESTS PASSED (float64)")


if __name__ == "__main__":
    main()
