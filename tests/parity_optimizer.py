"""Stage 4 parity tests: streamx C++ optimizers vs optimizer.py (streaming-drl reference).

Feeds IDENTICAL sequences of gradients, deltas, and reset flags to the C++
StreamingOptimizer and the reference torch StreamingOptimizer (and likewise
for BoundedOptimizer), over the parameter tensors of real layers
(Linear(3,4), Linear(4,2), Conv2d(1,2,2,1) -> 6 parameter tensors in
registration order: weight, bias per layer). Compares every parameter after
EVERY step, plus the final internal states (traces / max_v / exp_avg /
step counters), plus constructor validation errors. Both sides run float64,
so results must match to machine precision.

Run with the streaming-drl venv python (it has torch and optimizer.py):

  /data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_optimizer.py \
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


def compare(name, got, want, rtol=1e-12, atol=1e-15):
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    ok = np.allclose(got, want, rtol=rtol, atol=atol)
    abs_err = float(np.max(np.abs(got - want))) if got.size else 0.0
    print(f"  [{'OK' if ok else 'FAIL'}] {name:28s} max_abs={abs_err:.3e}")
    return ok


def build_agents(sx, torch):
    """C++ layers and matching flat python parameter tensors (same order/sizes)."""
    lin1 = sx.Linear(3, 4)      # weight 12, bias 4
    lin2 = sx.Linear(4, 2)      # weight 8, bias 2
    conv = sx.Conv2d(1, 2, 2, 1)  # weight 8, bias 2
    layers = [lin1, lin2, conv]
    sizes = [12, 4, 8, 2, 8, 2]

    # Identical initial values on both sides.
    rng = np.random.default_rng(100)
    flats = [0.5 * rng.standard_normal(s) for s in sizes]
    lin1.set_weight(flats[0].tolist())
    lin1.set_bias(flats[1].tolist())
    lin2.set_weight(flats[2].tolist())
    lin2.set_bias(flats[3].tolist())
    conv.set_weight(flats[4].tolist())
    conv.set_bias(flats[5].tolist())
    py_params = [torch.tensor(f, dtype=torch.float64, requires_grad=True) for f in flats]
    return layers, py_params, sizes


def delta_schedule(t, rng):
    if t % 11 == 5:
        return 0.0  # exact-zero delta steps
    return 5.0 * rng.standard_normal()


def test_streaming_optimizer(sx, ref_repo, config, seed):
    torch = torch_mod()
    label = f"StreamingOptimizer lr={config['lr']} gamma={config['gamma']} lamda={config['lamda']} beta={config['beta']} eps={config['eps']}"
    print(f"StreamingOptimizer test [{label}] seed={seed}")

    sys.path.insert(0, ref_repo)
    from optimizer import StreamingOptimizer as PyStreamingOptimizer

    layers, py_params, sizes = build_agents(sx, torch)
    cx_opt = sx.StreamingOptimizer(**config)
    for layer in layers:
        cx_opt.add_layer(layer)
    py_opt = PyStreamingOptimizer(py_params, **config)

    rng = np.random.default_rng(seed)
    total_steps = 60
    ok = True
    for t in range(total_steps):
        for i, s in enumerate(sizes):
            g = rng.standard_normal(s)
            cx_opt.set_grad(i, g.tolist())
            py_params[i].grad = torch.tensor(g, dtype=torch.float64)
        delta = delta_schedule(t, rng)
        reset = t % 9 == 4
        cx_opt.step(delta, reset)
        py_opt.step(delta, reset=reset)
        for i in range(len(sizes)):
            ok &= compare(f"step{t:03d} param[{i}]", cx_opt.param(i), py_params[i].detach().numpy())

    # Internal optimizer state after the run.
    for i, p in enumerate(py_params):
        ok &= compare(f"final trace[{i}]", cx_opt.trace(i), py_opt.state[p]["eligibility_trace"].numpy())
        ok &= compare(f"final max_v[{i}]", cx_opt.max_v(i), py_opt.state[p]["max_v"].numpy())
    return ok


def test_bounded_optimizer(sx, ref_repo):
    torch = torch_mod()
    print("BoundedOptimizer test [lr=3e-4, betas=(0.9, 0.999), eps=1e-8]")

    sys.path.insert(0, ref_repo)
    from optimizer import BoundedOptimizer as PyBoundedOptimizer

    layers, py_params, sizes = build_agents(sx, torch)
    cx_opt = sx.BoundedOptimizer(lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8)
    for layer in layers:
        cx_opt.add_layer(layer)
    py_opt = PyBoundedOptimizer(py_params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8)

    rng = np.random.default_rng(200)
    total_steps = 40
    ok = True
    for t in range(total_steps):
        for i, s in enumerate(sizes):
            g = rng.standard_normal(s)
            cx_opt.set_grad(i, g.tolist())
            py_params[i].grad = torch.tensor(g, dtype=torch.float64)
        cx_opt.step()
        py_opt.step()
        for i in range(len(sizes)):
            ok &= compare(f"step{t:03d} param[{i}]", cx_opt.param(i), py_params[i].detach().numpy())

    for i, p in enumerate(py_params):
        ok &= compare(f"final exp_avg[{i}]", cx_opt.exp_avg(i), py_opt.state[p]["exp_avg"].numpy())
        ok &= compare(f"final max_v[{i}]", cx_opt.max_v(i), py_opt.state[p]["max_v"].numpy())
        steps_py = py_opt.state[p]["step"]
        if int(steps_py) != cx_opt.step_count(i):
            print(f"  [FAIL] step_count[{i}]  cxx={cx_opt.step_count(i)} py={steps_py}")
            ok = False
        else:
            print(f"  [OK] step_count[{i}] = {steps_py}")
    return ok


def test_validation(sx, ref_repo):
    """Constructor validation must reject the same inputs as the reference."""
    torch = torch_mod()
    print("Validation test")
    sys.path.insert(0, ref_repo)
    from optimizer import StreamingOptimizer as PyStreamingOptimizer
    from optimizer import BoundedOptimizer as PyBoundedOptimizer

    py_params = [torch.zeros(4, dtype=torch.float64, requires_grad=True)]

    ok = True
    bad_streaming = [
        dict(lr=-1.0, gamma=0.99, lamda=0.8, beta=0.5),
        dict(lr=1e-4, gamma=0.99, lamda=0.8, beta=1.0),
        dict(lr=1e-4, gamma=0.99, lamda=0.8, beta=-0.1),
        dict(lr=1e-4, gamma=0.99, lamda=0.8, beta=0.5, eps=0.0),
    ]
    for kw in bad_streaming:
        py_raises = False
        try:
            PyStreamingOptimizer(py_params, **kw)
        except ValueError:
            py_raises = True
        cx_raises = False
        try:
            sx.StreamingOptimizer(**kw)
        except ValueError:
            cx_raises = True
        status = "OK" if (py_raises and cx_raises) else "FAIL"
        print(f"  [{status}] StreamingOptimizer rejects {kw}")
        ok &= py_raises and cx_raises

    bad_bounded = [
        dict(lr=-1.0, beta1=0.9, beta2=0.999),
        dict(lr=1e-4, beta1=1.0, beta2=0.999),
        dict(lr=1e-4, beta1=0.9, beta2=1.5),
        dict(lr=1e-4, beta1=0.9, beta2=0.999, eps=0.0),
    ]
    for kw in bad_bounded:
        py_raises = False
        try:
            py_kw = dict(kw)
            py_kw["betas"] = (py_kw.pop("beta1"), py_kw.pop("beta2"))
            PyBoundedOptimizer(py_params, **py_kw)
        except ValueError:
            py_raises = True
        cx_raises = False
        try:
            sx.BoundedOptimizer(**kw)
        except ValueError:
            cx_raises = True
        status = "OK" if (py_raises and cx_raises) else "FAIL"
        print(f"  [{status}] BoundedOptimizer rejects {kw}")
        ok &= py_raises and cx_raises
    return ok


def main():
    parser = argparse.ArgumentParser(description="Stage 4 optimizer parity tests vs optimizer.py")
    parser.add_argument("--streamx_site", type=str,
                        default="/data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages")
    parser.add_argument("--ref_repo", type=str, default="/data/alberta_1_&_2/streaming-drl")
    args = parser.parse_args()

    sx = import_streamx(args.streamx_site)
    print(f"streamx core: {sx.core_version()} (float64 core)")

    ok = True
    print("=" * 70)
    # The prescribed Stream-X configuration and a variation.
    ok &= test_streaming_optimizer(
        sx, args.ref_repo,
        dict(lr=3e-4, gamma=0.99, lamda=0.8, beta=0.99995, eps=1e-8), seed=101)
    ok &= test_streaming_optimizer(
        sx, args.ref_repo,
        dict(lr=1e-4, gamma=0.9, lamda=0.6, beta=0.999, eps=1e-6), seed=102)
    print("=" * 70)
    ok &= test_bounded_optimizer(sx, args.ref_repo)
    print("=" * 70)
    ok &= test_validation(sx, args.ref_repo)
    print("=" * 70)

    if not ok:
        print("PARITY FAILED")
        sys.exit(1)
    print("ALL OPTIMIZER PARITY TESTS PASSED (float64)")


if __name__ == "__main__":
    main()
