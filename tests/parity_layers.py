"""Stage 3 parity tests: streamx C++ layers vs PyTorch autograd (streaming-drl reference).

Precision: float64 ONLY (project decision — the core runs in double). The
torch reference below also runs float64, so correct implementations must
match to machine precision (~1e-15); any real formula mistake would blow past
these gates. The classic-control/MinAtar reference scripts use torch.float32
but are algorithmically identical.

Every layer is checked against the exact torch module used by the reference
scripts, with identical weights, inputs, and grad_outputs. The three composite
towers are the exact networks from the reference:

  dense  (stream_q.py StreamQ.q):   Linear -> LN -> LReLU -> Linear -> LN -> LReLU -> Linear
  minatar(stream_q_minatar.py):     Conv2d(4,16,3,1) -> Flatten -> LN -> LReLU
                                    -> Linear(1024,H) -> LN -> LReLU -> Linear(H,out)
  atari  (stream_q_atari.py):       Conv2d(4,32,8,5) -> LN -> LReLU
                                    -> Conv2d(32,64,4,3) -> LN -> LReLU
                                    -> Conv2d(64,64,3,2) -> LN -> LReLU
                                    -> Flatten -> Linear(256,H) -> LN -> LReLU -> Linear(H,out)

Run with the streaming-drl venv python (it has torch); both venvs are
CPython 3.11 so the compiled streamx extension can be loaded from its
site-packages directly:

  /data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_layers.py \
      --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages
"""

import argparse
import os
import sys

import numpy as np

_TORCH = None


def torch_mod():
    """Lazy torch import: only needed on the reference side of a check."""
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


def compare(name, got, want, rtol, atol):
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    ok = np.allclose(got, want, rtol=rtol, atol=atol)
    abs_err = float(np.max(np.abs(got - want))) if got.size else 0.0
    rel_err = abs_err / max(float(np.max(np.abs(want))), 1e-30) if got.size else 0.0
    print(f"  [{'OK' if ok else 'FAIL'}] {name:24s} max_abs={abs_err:.3e} max_rel={rel_err:.3e}")
    return ok


def make_tensor(values, shape):
    values = np.asarray(values, dtype=np.float64)
    return SX_TENSOR(values.reshape(-1).tolist(), list(shape))


def check_io(layer, tx, ty, rtol, atol, results):
    results.append(compare("output", layer.output().values, ty.detach().numpy(), rtol, atol))
    results.append(compare("input_grad", layer.input_grad().values, tx.grad.numpy(), rtol, atol))


def copy_weights(tnet, cxx_params):
    """Copy torch Linear/Conv2d weights+bias into the matching C++ layers, in order."""
    torch = torch_mod()
    tidx = 0
    for m in tnet:
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            w = m.weight.detach().numpy().copy()
            b = m.bias.detach().numpy().copy()
            cxx_params[tidx].set_weight(w.reshape(-1).tolist())
            cxx_params[tidx].set_bias(b.tolist())
            tidx += 1


def compare_params(cxx_params, tnet, rtol, atol, results):
    torch = torch_mod()
    tidx = 0
    for m in tnet:
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            results.append(compare(f"wgrad[{tidx}]", cxx_params[tidx].weight_grad(),
                                   m.weight.grad.numpy().reshape(-1), rtol, atol))
            results.append(compare(f"bgrad[{tidx}]", cxx_params[tidx].bias_grad(),
                                   m.bias.grad.numpy(), rtol, atol))
            tidx += 1


def test_linear(rtol, atol):
    torch = torch_mod()
    print("Linear test")
    rng = np.random.default_rng(0)
    n_in, n_out = 7, 11
    w = 0.5 * rng.standard_normal((n_out, n_in))
    b = 0.1 * rng.standard_normal(n_out)
    x = rng.standard_normal(n_in)
    g = rng.standard_normal(n_out)

    layer = SX_LINEAR(n_in, n_out)
    layer.set_weight(w.reshape(-1).tolist())
    layer.set_bias(b.tolist())
    layer.forward(make_tensor(x, [n_in]))
    layer.backward(make_tensor(g, [n_out]))

    tlayer = torch.nn.Linear(n_in, n_out, dtype=torch.float64)
    with torch.no_grad():
        tlayer.weight.copy_(torch.from_numpy(w))
        tlayer.bias.copy_(torch.from_numpy(b))
    tx = torch.tensor(x, requires_grad=True)
    ty = tlayer(tx)
    ty.backward(torch.tensor(g))

    results = []
    check_io(layer, tx, ty, rtol, atol, results)
    results.append(compare("weight_grad", layer.weight_grad(), tlayer.weight.grad.numpy().reshape(-1), rtol, atol))
    results.append(compare("bias_grad", layer.bias_grad(), tlayer.bias.grad.numpy(), rtol, atol))
    return all(results)


def test_conv2d(rtol, atol, in_c, out_c, k, s, in_h, in_w, seed):
    torch = torch_mod()
    print(f"Conv2d test C {in_c}->{out_c} k={k} s={s} on ({in_c},{in_h},{in_w})")
    rng = np.random.default_rng(seed)
    w = 0.2 * rng.standard_normal((out_c, in_c, k, k))
    b = 0.1 * rng.standard_normal(out_c)
    x = rng.standard_normal((in_c, in_h, in_w))
    out_h = (in_h - k) // s + 1
    out_w = (in_w - k) // s + 1
    g = rng.standard_normal((out_c, out_h, out_w))

    layer = SX_CONV2D(in_c, out_c, k, s)
    layer.set_weight(w.reshape(-1).tolist())
    layer.set_bias(b.tolist())
    layer.forward(make_tensor(x, [in_c, in_h, in_w]))
    layer.backward(make_tensor(g, [out_c, out_h, out_w]))

    tlayer = torch.nn.Conv2d(in_c, out_c, k, stride=s, dtype=torch.float64)
    with torch.no_grad():
        tlayer.weight.copy_(torch.from_numpy(w))
        tlayer.bias.copy_(torch.from_numpy(b))
    tx = torch.tensor(x, requires_grad=True)
    ty = tlayer(tx)
    ty.backward(torch.tensor(g))

    results = []
    check_io(layer, tx, ty, rtol, atol, results)
    results.append(compare("weight_grad", layer.weight_grad(), tlayer.weight.grad.numpy().reshape(-1), rtol, atol))
    results.append(compare("bias_grad", layer.bias_grad(), tlayer.bias.grad.numpy(), rtol, atol))
    return all(results)


def test_layernorm(rtol, atol, shape, seed):
    torch = torch_mod()
    print(f"LayerNorm test shape={shape}")
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape)
    g = rng.standard_normal(shape)

    layer = SX_LAYERNORM()
    layer.forward(make_tensor(x, shape))
    layer.backward(make_tensor(g, shape))

    tlayer = torch.nn.LayerNorm(list(shape), elementwise_affine=False, dtype=torch.float64)
    tx = torch.tensor(x, requires_grad=True)
    ty = tlayer(tx)
    ty.backward(torch.tensor(g))

    results = []
    check_io(layer, tx, ty, rtol, atol, results)
    return all(results)


def run_activation(rtol, atol, ctor, tfunc, x, g):
    torch = torch_mod()
    layer = ctor()
    layer.forward(make_tensor(x, [len(x)]))
    layer.backward(make_tensor(g, [len(g)]))
    tx = torch.tensor(x, requires_grad=True)
    ty = tfunc(tx)
    ty.backward(torch.tensor(g))
    results = []
    check_io(layer, tx, ty, rtol, atol, results)
    return all(results)


def test_activations(rtol, atol):
    import torch.nn.functional as F

    torch = torch_mod()
    print("Activation tests")
    rng = np.random.default_rng(3)
    x = 40 * rng.uniform(-1.0, 1.0, size=257)  # includes the softplus threshold branch
    g = rng.standard_normal(257)
    ok_leaky = run_activation(rtol, atol, SX_LEAKYRELU, F.leaky_relu, x, g)
    ok_soft = run_activation(rtol, atol, SX_SOFTPLUS, F.softplus, x, g)
    ok_tanh = run_activation(rtol, atol, SX_TANH, torch.tanh, x, g)
    return ok_leaky and ok_soft and ok_tanh


def test_flatten(rtol, atol):
    torch = torch_mod()
    print("Flatten test")
    rng = np.random.default_rng(4)
    shape = (16, 8, 8)
    x = rng.standard_normal(shape)
    g = rng.standard_normal(int(np.prod(shape)))

    layer = SX_FLATTEN()
    layer.forward(make_tensor(x, shape))
    layer.backward(make_tensor(g, [int(np.prod(shape))]))

    tflat = torch.nn.Flatten(start_dim=0)
    tx = torch.tensor(x, requires_grad=True)
    ty = tflat(tx)
    ty.backward(torch.tensor(g))

    results = []
    check_io(layer, tx, ty, rtol, atol, results)
    return all(results)


def test_tower_dense(rtol, atol):
    """Exact stream_q.py StreamQ.q tower (dense, classic control)."""
    torch = torch_mod()
    print("Tower dense test [StreamQ dense, stream_q.py]")
    rng = np.random.default_rng(10)
    n_obs, hidden, n_actions = 4, 128, 3
    x = rng.standard_normal(n_obs)
    g = rng.standard_normal(n_actions)

    tnet = torch.nn.Sequential(
        torch.nn.Linear(n_obs, hidden, dtype=torch.float64),
        torch.nn.LayerNorm(hidden, elementwise_affine=False, dtype=torch.float64),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(hidden, hidden, dtype=torch.float64),
        torch.nn.LayerNorm(hidden, elementwise_affine=False, dtype=torch.float64),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(hidden, n_actions, dtype=torch.float64),
    )

    lin1 = SX_LINEAR(n_obs, hidden)
    ln1 = SX_LAYERNORM()
    act1 = SX_LEAKYRELU()
    lin2 = SX_LINEAR(hidden, hidden)
    ln2 = SX_LAYERNORM()
    act2 = SX_LEAKYRELU()
    lin3 = SX_LINEAR(hidden, n_actions)
    copy_weights(tnet, [lin1, lin2, lin3])

    lin1.forward(make_tensor(x, [n_obs]))
    ln1.forward(lin1.output())
    act1.forward(ln1.output())
    lin2.forward(act1.output())
    ln2.forward(lin2.output())
    act2.forward(ln2.output())
    lin3.forward(act2.output())
    lin3.backward(make_tensor(g, [n_actions]))
    act2.backward(lin3.input_grad())
    ln2.backward(act2.input_grad())
    lin2.backward(ln2.input_grad())
    act1.backward(lin2.input_grad())
    ln1.backward(act1.input_grad())
    lin1.backward(ln1.input_grad())

    tx = torch.tensor(x, requires_grad=True)
    ty = tnet(tx)
    ty.backward(torch.tensor(g))

    results = [compare("output", lin3.output().values, ty.detach().numpy(), rtol, atol),
               compare("input_grad", lin1.input_grad().values, tx.grad.numpy(), rtol, atol)]
    compare_params([lin1, lin2, lin3], tnet, rtol, atol, results)
    return all(results)


def test_tower_minatar(rtol, atol):
    """Exact stream_q_minatar.py StreamQ tower (conv, MinAtar 10x10x4)."""
    torch = torch_mod()
    print("Tower minatar test [StreamQ MinAtar, stream_q_minatar.py]")
    rng = np.random.default_rng(11)
    n_channels, hidden, n_actions = 4, 128, 5
    x = rng.standard_normal((n_channels, 10, 10))
    g = rng.standard_normal(n_actions)

    tnet = torch.nn.Sequential(
        torch.nn.Conv2d(n_channels, 16, 3, stride=1, dtype=torch.float64),
        torch.nn.Flatten(start_dim=0),
        torch.nn.LayerNorm(1024, elementwise_affine=False, dtype=torch.float64),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(1024, hidden, dtype=torch.float64),
        torch.nn.LayerNorm(hidden, elementwise_affine=False, dtype=torch.float64),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(hidden, n_actions, dtype=torch.float64),
    )

    conv1 = SX_CONV2D(n_channels, 16, 3, 1)
    flat = SX_FLATTEN()
    ln1 = SX_LAYERNORM()
    act1 = SX_LEAKYRELU()
    lin1 = SX_LINEAR(1024, hidden)
    ln2 = SX_LAYERNORM()
    act2 = SX_LEAKYRELU()
    lin2 = SX_LINEAR(hidden, n_actions)
    copy_weights(tnet, [conv1, lin1, lin2])

    conv1.forward(make_tensor(x, [n_channels, 10, 10]))
    flat.forward(conv1.output())
    ln1.forward(flat.output())
    act1.forward(ln1.output())
    lin1.forward(act1.output())
    ln2.forward(lin1.output())
    act2.forward(ln2.output())
    lin2.forward(act2.output())
    lin2.backward(make_tensor(g, [n_actions]))
    act2.backward(lin2.input_grad())
    ln2.backward(act2.input_grad())
    lin1.backward(ln2.input_grad())
    act1.backward(lin1.input_grad())
    ln1.backward(act1.input_grad())
    flat.backward(ln1.input_grad())
    conv1.backward(flat.input_grad())

    tx = torch.tensor(x, requires_grad=True)
    ty = tnet(tx)
    ty.backward(torch.tensor(g))

    results = [compare("output", lin2.output().values, ty.detach().numpy(), rtol, atol),
               compare("input_grad", conv1.input_grad().values, tx.grad.numpy(), rtol, atol)]
    compare_params([conv1, lin1, lin2], tnet, rtol, atol, results)
    return all(results)


def test_tower_atari(rtol, atol):
    """Exact stream_q_atari.py StreamQ tower (conv)."""
    torch = torch_mod()
    print("Tower atari test [StreamQ Atari, stream_q_atari.py]")
    rng = np.random.default_rng(12)
    hidden, n_actions = 64, 4
    x = rng.standard_normal((4, 84, 84))
    g = rng.standard_normal(n_actions)

    tnet = torch.nn.Sequential(
        torch.nn.Conv2d(4, 32, 8, stride=5, dtype=torch.float64),
        torch.nn.LayerNorm([32, 16, 16], elementwise_affine=False, dtype=torch.float64),
        torch.nn.LeakyReLU(),
        torch.nn.Conv2d(32, 64, 4, stride=3, dtype=torch.float64),
        torch.nn.LayerNorm([64, 5, 5], elementwise_affine=False, dtype=torch.float64),
        torch.nn.LeakyReLU(),
        torch.nn.Conv2d(64, 64, 3, stride=2, dtype=torch.float64),
        torch.nn.LayerNorm([64, 2, 2], elementwise_affine=False, dtype=torch.float64),
        torch.nn.LeakyReLU(),
        torch.nn.Flatten(start_dim=0),
        torch.nn.Linear(256, hidden, dtype=torch.float64),
        torch.nn.LayerNorm(hidden, elementwise_affine=False, dtype=torch.float64),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(hidden, n_actions, dtype=torch.float64),
    )

    conv1 = SX_CONV2D(4, 32, 8, 5)
    ln1 = SX_LAYERNORM()
    act1 = SX_LEAKYRELU()
    conv2 = SX_CONV2D(32, 64, 4, 3)
    ln2 = SX_LAYERNORM()
    act2 = SX_LEAKYRELU()
    conv3 = SX_CONV2D(64, 64, 3, 2)
    ln3 = SX_LAYERNORM()
    act3 = SX_LEAKYRELU()
    flat = SX_FLATTEN()
    lin1 = SX_LINEAR(256, hidden)
    ln4 = SX_LAYERNORM()
    act4 = SX_LEAKYRELU()
    lin2 = SX_LINEAR(hidden, n_actions)
    copy_weights(tnet, [conv1, conv2, conv3, lin1, lin2])

    conv1.forward(make_tensor(x, [4, 84, 84]))
    ln1.forward(conv1.output())
    act1.forward(ln1.output())
    conv2.forward(act1.output())
    ln2.forward(conv2.output())
    act2.forward(ln2.output())
    conv3.forward(act2.output())
    ln3.forward(conv3.output())
    act3.forward(ln3.output())
    flat.forward(act3.output())
    lin1.forward(flat.output())
    ln4.forward(lin1.output())
    act4.forward(ln4.output())
    lin2.forward(act4.output())
    lin2.backward(make_tensor(g, [n_actions]))
    act4.backward(lin2.input_grad())
    ln4.backward(act4.input_grad())
    lin1.backward(ln4.input_grad())
    flat.backward(lin1.input_grad())
    act3.backward(flat.input_grad())
    ln3.backward(act3.input_grad())
    conv3.backward(ln3.input_grad())
    act2.backward(conv3.input_grad())
    ln2.backward(act2.input_grad())
    conv2.backward(ln2.input_grad())
    act1.backward(conv2.input_grad())
    ln1.backward(act1.input_grad())
    conv1.backward(ln1.input_grad())

    tx = torch.tensor(x, requires_grad=True)
    ty = tnet(tx)
    ty.backward(torch.tensor(g))

    results = [compare("output", lin2.output().values, ty.detach().numpy(), rtol, atol),
               compare("input_grad", conv1.input_grad().values, tx.grad.numpy(), rtol, atol)]
    compare_params([conv1, conv2, conv3, lin1, lin2], tnet, rtol, atol, results)
    return all(results)


def main():
    parser = argparse.ArgumentParser(description="Stage 3 layer parity tests vs PyTorch (float64)")
    parser.add_argument("--streamx_site", type=str,
                        default="/data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages",
                        help="streamx venv site-packages holding the compiled streamx_core")
    args = parser.parse_args()

    sx = import_streamx(args.streamx_site)
    print(f"streamx core: {sx.core_version()} (float64 core)")

    # Bind the module classes once for the whole test run.
    global SX_TENSOR, SX_LINEAR, SX_CONV2D, SX_LAYERNORM, SX_LEAKYRELU, SX_SOFTPLUS, SX_TANH, SX_FLATTEN
    SX_TENSOR = sx.Tensor
    SX_LINEAR = sx.Linear
    SX_CONV2D = sx.Conv2d
    SX_LAYERNORM = sx.LayerNorm
    SX_LEAKYRELU = sx.LeakyReLU
    SX_SOFTPLUS = sx.Softplus
    SX_TANH = sx.Tanh
    SX_FLATTEN = sx.Flatten

    print("=" * 70)
    # float64 on both sides: a correct implementation must match to machine
    # precision, so the gates are tight.
    ok = True
    ok &= test_linear(rtol=1e-9, atol=1e-12)
    # MinAtar conv (stream_q_minatar.py) and first Atari conv (stream_q_atari.py)
    ok &= test_conv2d(rtol=1e-9, atol=1e-12, in_c=4, out_c=16, k=3, s=1, in_h=10, in_w=10, seed=1)
    ok &= test_conv2d(rtol=1e-9, atol=1e-12, in_c=4, out_c=32, k=8, s=5, in_h=84, in_w=84, seed=2)
    ok &= test_layernorm(rtol=1e-9, atol=1e-12, shape=(128,), seed=5)
    ok &= test_layernorm(rtol=1e-9, atol=1e-12, shape=(32, 16, 16), seed=6)
    ok &= test_activations(rtol=1e-9, atol=1e-12)
    ok &= test_flatten(rtol=1e-9, atol=1e-12)
    ok &= test_tower_dense(rtol=1e-9, atol=1e-12)
    ok &= test_tower_minatar(rtol=1e-9, atol=1e-12)
    ok &= test_tower_atari(rtol=1e-9, atol=1e-12)
    print("=" * 70)

    if not ok:
        print("PARITY FAILED")
        sys.exit(1)
    print("ALL PARITY TESTS PASSED (float64)")


if __name__ == "__main__":
    main()
