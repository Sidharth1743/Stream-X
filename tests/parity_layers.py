"""Stage 3 parity tests: streamx C++ layers vs PyTorch autograd (streaming-drl reference).

Every layer is checked against the exact torch module used by the reference
scripts, with identical weights, inputs, and grad_outputs, in float32 AND
float64. The three composite towers are the exact networks from the reference:

  dense  (stream_q.py StreamQ.q):   Linear -> LN -> LReLU -> Linear -> LN -> LReLU -> Linear
  minatar(stream_q_minatar.py):     Conv2d(4,16,3,1) -> Flatten -> LN -> LReLU
                                    -> Linear(1024,H) -> LN -> LReLU -> Linear(H,out)
  atari  (stream_q_atari.py, f64):  Conv2d(4,32,8,5) -> LN -> LReLU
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


def t_dtype(dt):
    """Map the numpy dtype to the matching torch dtype."""
    import torch

    return torch.float32 if dt == np.float32 else torch.float64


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


def make_tensor(cx, values, shape):
    values = np.asarray(values)
    return cx["Tensor"](values.reshape(-1).tolist(), list(shape))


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


def test_linear(cx, dt, rtol, atol):
    torch = torch_mod()
    print(f"Linear test ({dt})")
    rng = np.random.default_rng(0)
    n_in, n_out = 7, 11
    w = (0.5 * rng.standard_normal((n_out, n_in))).astype(dt)
    b = (0.1 * rng.standard_normal(n_out)).astype(dt)
    x = rng.standard_normal(n_in).astype(dt)
    g = rng.standard_normal(n_out).astype(dt)

    layer = cx["Linear"](n_in, n_out)
    layer.set_weight(w.reshape(-1).tolist())
    layer.set_bias(b.tolist())
    layer.forward(make_tensor(cx, x, [n_in]))
    layer.backward(make_tensor(cx, g, [n_out]))

    tlayer = torch.nn.Linear(n_in, n_out, dtype=t_dtype(dt))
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


def test_conv2d(cx, dt, rtol, atol, in_c, out_c, k, s, in_h, in_w, seed):
    torch = torch_mod()
    print(f"Conv2d test ({dt}) C {in_c}->{out_c} k={k} s={s} on ({in_c},{in_h},{in_w})")
    rng = np.random.default_rng(seed)
    w = (0.2 * rng.standard_normal((out_c, in_c, k, k))).astype(dt)
    b = (0.1 * rng.standard_normal(out_c)).astype(dt)
    x = rng.standard_normal((in_c, in_h, in_w)).astype(dt)
    out_h = (in_h - k) // s + 1
    out_w = (in_w - k) // s + 1
    g = rng.standard_normal((out_c, out_h, out_w)).astype(dt)

    layer = cx["Conv2d"](in_c, out_c, k, s)
    layer.set_weight(w.reshape(-1).tolist())
    layer.set_bias(b.tolist())
    layer.forward(make_tensor(cx, x, [in_c, in_h, in_w]))
    layer.backward(make_tensor(cx, g, [out_c, out_h, out_w]))

    tlayer = torch.nn.Conv2d(in_c, out_c, k, stride=s, dtype=t_dtype(dt))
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


def test_layernorm(cx, dt, rtol, atol, shape, seed):
    torch = torch_mod()
    print(f"LayerNorm test ({dt}) shape={shape}")
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape).astype(dt)
    g = rng.standard_normal(shape).astype(dt)

    layer = cx["LayerNorm"]()
    layer.forward(make_tensor(cx, x, shape))
    layer.backward(make_tensor(cx, g, shape))

    tlayer = torch.nn.LayerNorm(list(shape), elementwise_affine=False, dtype=t_dtype(dt))
    tx = torch.tensor(x, requires_grad=True)
    ty = tlayer(tx)
    ty.backward(torch.tensor(g))

    results = []
    check_io(layer, tx, ty, rtol, atol, results)
    return all(results)


def run_activation(cx, dt, rtol, atol, ctor, tfunc, x, g):
    torch = torch_mod()
    layer = ctor()
    layer.forward(make_tensor(cx, x, [len(x)]))
    layer.backward(make_tensor(cx, g, [len(g)]))
    tx = torch.tensor(x, requires_grad=True)
    ty = tfunc(tx)
    ty.backward(torch.tensor(g))
    results = []
    check_io(layer, tx, ty, rtol, atol, results)
    return all(results)


def test_activations(cx, dt, rtol, atol):
    import torch.nn.functional as F

    torch = torch_mod()
    print(f"Activation tests ({dt})")
    rng = np.random.default_rng(3)
    x = (40 * rng.uniform(-1.0, 1.0, size=257)).astype(dt)  # includes the softplus threshold branch
    g = rng.standard_normal(257).astype(dt)
    ok_leaky = run_activation(cx, dt, rtol, atol, cx["LeakyReLU"], F.leaky_relu, x, g)
    ok_soft = run_activation(cx, dt, rtol, atol, cx["Softplus"], F.softplus, x, g)
    ok_tanh = run_activation(cx, dt, rtol, atol, cx["Tanh"], torch.tanh, x, g)
    return ok_leaky and ok_soft and ok_tanh


def test_flatten(cx, dt, rtol, atol):
    torch = torch_mod()
    print(f"Flatten test ({dt})")
    rng = np.random.default_rng(4)
    shape = (16, 8, 8)
    x = rng.standard_normal(shape).astype(dt)
    g = rng.standard_normal((int(np.prod(shape)),)).astype(dt)

    layer = cx["Flatten"]()
    layer.forward(make_tensor(cx, x, shape))
    layer.backward(make_tensor(cx, g, [int(np.prod(shape))]))

    tflat = torch.nn.Flatten(start_dim=0)
    tx = torch.tensor(x, requires_grad=True)
    ty = tflat(tx)
    ty.backward(torch.tensor(g))

    results = []
    check_io(layer, tx, ty, rtol, atol, results)
    return all(results)


def test_tower_dense(cx, dt, rtol, atol):
    """Exact stream_q.py StreamQ.q tower (dense, classic control)."""
    torch = torch_mod()
    print(f"Tower dense test ({dt}) [StreamQ dense, stream_q.py]")
    rng = np.random.default_rng(10)
    n_obs, hidden, n_actions = 4, 128, 3
    x = rng.standard_normal(n_obs).astype(dt)
    g = rng.standard_normal(n_actions).astype(dt)

    tnet = torch.nn.Sequential(
        torch.nn.Linear(n_obs, hidden, dtype=t_dtype(dt)),
        torch.nn.LayerNorm(hidden, elementwise_affine=False, dtype=t_dtype(dt)),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(hidden, hidden, dtype=t_dtype(dt)),
        torch.nn.LayerNorm(hidden, elementwise_affine=False, dtype=t_dtype(dt)),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(hidden, n_actions, dtype=t_dtype(dt)),
    )

    lin1 = cx["Linear"](n_obs, hidden)
    ln1 = cx["LayerNorm"]()
    act1 = cx["LeakyReLU"]()
    lin2 = cx["Linear"](hidden, hidden)
    ln2 = cx["LayerNorm"]()
    act2 = cx["LeakyReLU"]()
    lin3 = cx["Linear"](hidden, n_actions)
    copy_weights(tnet, [lin1, lin2, lin3])

    xt = make_tensor(cx, x, [n_obs])
    lin1.forward(xt)
    ln1.forward(lin1.output())
    act1.forward(ln1.output())
    lin2.forward(act1.output())
    ln2.forward(lin2.output())
    act2.forward(ln2.output())
    lin3.forward(act2.output())
    lin3.backward(make_tensor(cx, g, [n_actions]))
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


def test_tower_minatar(cx, dt, rtol, atol):
    """Exact stream_q_minatar.py StreamQ tower (conv, MinAtar 10x10x4)."""
    torch = torch_mod()
    print(f"Tower minatar test ({dt}) [StreamQ MinAtar, stream_q_minatar.py]")
    rng = np.random.default_rng(11)
    n_channels, hidden, n_actions = 4, 128, 5
    x = rng.standard_normal((n_channels, 10, 10)).astype(dt)
    g = rng.standard_normal(n_actions).astype(dt)

    tnet = torch.nn.Sequential(
        torch.nn.Conv2d(n_channels, 16, 3, stride=1, dtype=t_dtype(dt)),
        torch.nn.Flatten(start_dim=0),
        torch.nn.LayerNorm(1024, elementwise_affine=False, dtype=t_dtype(dt)),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(1024, hidden, dtype=t_dtype(dt)),
        torch.nn.LayerNorm(hidden, elementwise_affine=False, dtype=t_dtype(dt)),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(hidden, n_actions, dtype=t_dtype(dt)),
    )

    conv1 = cx["Conv2d"](n_channels, 16, 3, 1)
    flat = cx["Flatten"]()
    ln1 = cx["LayerNorm"]()
    act1 = cx["LeakyReLU"]()
    lin1 = cx["Linear"](1024, hidden)
    ln2 = cx["LayerNorm"]()
    act2 = cx["LeakyReLU"]()
    lin2 = cx["Linear"](hidden, n_actions)
    copy_weights(tnet, [conv1, lin1, lin2])

    xt = make_tensor(cx, x, [n_channels, 10, 10])
    conv1.forward(xt)
    flat.forward(conv1.output())
    ln1.forward(flat.output())
    act1.forward(ln1.output())
    lin1.forward(act1.output())
    ln2.forward(lin1.output())
    act2.forward(ln2.output())
    lin2.forward(act2.output())
    lin2.backward(make_tensor(cx, g, [n_actions]))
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


def test_tower_atari(cx, dt, rtol, atol):
    """Exact stream_q_atari.py StreamQ tower (conv, run as float64 in the reference)."""
    torch = torch_mod()
    print(f"Tower atari test ({dt}) [StreamQ Atari, stream_q_atari.py]")
    rng = np.random.default_rng(12)
    hidden, n_actions = 64, 4
    x = rng.standard_normal((4, 84, 84)).astype(dt)
    g = rng.standard_normal(n_actions).astype(dt)

    tnet = torch.nn.Sequential(
        torch.nn.Conv2d(4, 32, 8, stride=5, dtype=t_dtype(dt)),
        torch.nn.LayerNorm([32, 16, 16], elementwise_affine=False, dtype=t_dtype(dt)),
        torch.nn.LeakyReLU(),
        torch.nn.Conv2d(32, 64, 4, stride=3, dtype=t_dtype(dt)),
        torch.nn.LayerNorm([64, 5, 5], elementwise_affine=False, dtype=t_dtype(dt)),
        torch.nn.LeakyReLU(),
        torch.nn.Conv2d(64, 64, 3, stride=2, dtype=t_dtype(dt)),
        torch.nn.LayerNorm([64, 2, 2], elementwise_affine=False, dtype=t_dtype(dt)),
        torch.nn.LeakyReLU(),
        torch.nn.Flatten(start_dim=0),
        torch.nn.Linear(256, hidden, dtype=t_dtype(dt)),
        torch.nn.LayerNorm(hidden, elementwise_affine=False, dtype=t_dtype(dt)),
        torch.nn.LeakyReLU(),
        torch.nn.Linear(hidden, n_actions, dtype=t_dtype(dt)),
    )

    conv1 = cx["Conv2d"](4, 32, 8, 5)
    ln1 = cx["LayerNorm"]()
    act1 = cx["LeakyReLU"]()
    conv2 = cx["Conv2d"](32, 64, 4, 3)
    ln2 = cx["LayerNorm"]()
    act2 = cx["LeakyReLU"]()
    conv3 = cx["Conv2d"](64, 64, 3, 2)
    ln3 = cx["LayerNorm"]()
    act3 = cx["LeakyReLU"]()
    flat = cx["Flatten"]()
    lin1 = cx["Linear"](256, hidden)
    ln4 = cx["LayerNorm"]()
    act4 = cx["LeakyReLU"]()
    lin2 = cx["Linear"](hidden, n_actions)
    copy_weights(tnet, [conv1, conv2, conv3, lin1, lin2])

    xt = make_tensor(cx, x, [4, 84, 84])
    conv1.forward(xt)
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
    lin2.backward(make_tensor(cx, g, [n_actions]))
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


def run_dtype(sx, dt, rtol, atol):
    suffix = "" if dt == np.float32 else "64"
    cx = {name: getattr(sx, name + suffix)
          for name in ["Tensor", "Linear", "Conv2d", "LayerNorm", "LeakyReLU", "Softplus", "Tanh", "Flatten"]}
    ok = True
    ok &= test_linear(cx, dt, rtol, atol)
    # MinAtar conv (stream_q_minatar.py) and first Atari conv (stream_q_atari.py)
    ok &= test_conv2d(cx, dt, rtol, atol, 4, 16, 3, 1, 10, 10, seed=1)
    ok &= test_conv2d(cx, dt, rtol, atol, 4, 32, 8, 5, 84, 84, seed=2)
    ok &= test_layernorm(cx, dt, rtol, atol, (128,), seed=5)
    ok &= test_layernorm(cx, dt, rtol, atol, (32, 16, 16), seed=6)
    ok &= test_activations(cx, dt, rtol, atol)
    ok &= test_flatten(cx, dt, rtol, atol)
    ok &= test_tower_dense(cx, dt, rtol, atol)
    ok &= test_tower_minatar(cx, dt, rtol, atol)
    ok &= test_tower_atari(cx, dt, rtol, atol)
    return ok


def main():
    parser = argparse.ArgumentParser(description="Stage 3 layer parity tests vs PyTorch")
    parser.add_argument("--streamx_site", type=str,
                        default="/data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages",
                        help="streamx venv site-packages holding the compiled streamx_core")
    args = parser.parse_args()

    sx = import_streamx(args.streamx_site)
    print(f"streamx core: {sx.core_version()}")

    results = {}
    print("=" * 70)
    results["float32"] = run_dtype(sx, np.float32, rtol=1e-4, atol=1e-5)
    print("=" * 70)
    results["float64"] = run_dtype(sx, np.float64, rtol=1e-9, atol=1e-12)
    print("=" * 70)

    failed = [name for name, ok in results.items() if not ok]
    if failed:
        print("PARITY FAILED for:", ", ".join(failed))
        sys.exit(1)
    print("ALL PARITY TESTS PASSED (float32 and float64)")


if __name__ == "__main__":
    main()
