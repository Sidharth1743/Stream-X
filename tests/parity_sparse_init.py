"""Stage 5 parity tests: streamx C++ sparse_init vs sparse_init.py (streaming-drl reference).

The ERK sparsity ALLOCATION is deterministic and must match exactly (both
sides float64). The drawn weight values follow the same distributions but
come from different RNGs (std::mt19937_64 vs torch's generator) by design,
so values are compared statistically: identical per-row zero counts (deterministic),
identical totals, biases zeroed, uniform bounds respected, and matching
nonzero-value mean/std within sampling noise.

Run with the streaming-drl venv python (it has torch and sparse_init.py):

  /data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_sparse_init.py \
      --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages \
      --ref_repo /data/alberta_1_&_2/streaming-drl
"""

import argparse
import math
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


def compare_exact(name, got, want):
    ok = got == want
    print(f"  [{'OK' if ok else 'FAIL'}] {name:34s} cxx={got} py={want}")
    return ok


def compare_floats(name, got, want, rtol=1e-12, atol=1e-15):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    ok = np.allclose(got, want, rtol=rtol, atol=atol)
    err = float(np.max(np.abs(got - want))) if got.size else 0.0
    print(f"  [{'OK' if ok else 'FAIL'}] {name:34s} max_abs={err:.3e}")
    return ok


def check_close(name, got, want, rel_tol):
    ok = abs(got - want) <= rel_tol * max(abs(want), 1e-30)
    print(f"  [{'OK' if ok else 'FAIL'}] {name:34s} cxx={got:.6f} py={want:.6f}")
    return ok


def row_zero_counts(weight_values, shape):
    """Zero count per row: rows are shape[0], width = product of remaining dims."""
    w = np.asarray(weight_values, dtype=np.float64).reshape(shape)
    rows = w.reshape(shape[0], -1)
    return (rows == 0.0).sum(axis=1).tolist()


def run_scenario(sx, torch, sparse_init_py, name, linear_spec, conv_spec, target_sparsity, seed,
                 init_type="uniform", min_density=0.0, max_density=1.0, min_active=0):
    print(f"Scenario {name}: linears={linear_spec} convs={conv_spec} s={target_sparsity} "
          f"type={init_type} min_density={min_density} max_density={max_density} min_active={min_active}")

    # ---- reference side ----
    py_linears = [torch.nn.Linear(i, o, dtype=torch.float64) for (i, o) in linear_spec]
    py_convs = [torch.nn.Conv2d(ci, co, k, stride=s, dtype=torch.float64) for (ci, co, k, s) in conv_spec]
    py_modules = py_linears + py_convs  # order matches the C++ [linears..., convs...]
    py_alloc_map = sparse_init_py(py_modules, target_sparsity, type=init_type, seed=seed,
                                  min_density=min_density, max_density=max_density, min_active=min_active)
    py_alloc = [py_alloc_map[m] for m in py_modules]

    # ---- C++ side ----
    cx_linears = [sx.Linear(i, o) for (i, o) in linear_spec]
    cx_convs = [sx.Conv2d(ci, co, k, s) for (ci, co, k, s) in conv_spec]
    cx_alloc = sx.sparse_init(cx_linears, cx_convs, target_sparsity, init_type=init_type, seed=seed,
                              min_density=min_density, max_density=max_density, min_active=min_active)

    all_layers = cx_linears + cx_convs
    py_layers = py_linears + py_convs

    ok = True
    ok &= compare_floats("allocation", cx_alloc, py_alloc)
    ok &= compare_exact("allocation length", len(cx_alloc), len(py_modules))

    total_nonzeros_cx = 0
    total_nonzeros_py = 0
    for idx, (layer_cx, layer_py) in enumerate(zip(all_layers, py_layers)):
        w_cx = np.asarray(layer_cx.weight(), dtype=np.float64)
        w_py = layer_py.weight.detach().numpy().copy()
        shape = tuple(layer_cx.weight_shape())
        b_cx = np.asarray(layer_cx.bias(), dtype=np.float64)
        b_py = layer_py.bias.detach().numpy().copy()

        # Deterministic per-row zero counts must be identical.
        zc_cx = row_zero_counts(w_cx, shape)
        zc_py = row_zero_counts(w_py, shape)
        ok &= compare_exact(f"layer{idx} row zero counts", zc_cx, zc_py)

        # Total nonzeros identical, and bias zeroed on both sides.
        nz_cx = int((w_cx != 0.0).sum())
        nz_py = int((w_py != 0.0).sum())
        total_nonzeros_cx += nz_cx
        total_nonzeros_py += nz_py
        ok &= compare_exact(f"layer{idx} nonzeros", nz_cx, nz_py)
        ok &= compare_exact(f"layer{idx} bias zeroed", int((b_cx != 0.0).sum()), 0)
        ok &= compare_exact(f"layer{idx} py bias zeroed", int((b_py != 0.0).sum()), 0)

        # Distribution checks: bounds (uniform) and matching mean/std within
        # sampling noise (values come from different RNGs by design).
        sparsity = cx_alloc[idx]
        if len(shape) == 2:
            row_width = shape[1]
        else:
            row_width = shape[1] * shape[2] * shape[3]
        scale = math.sqrt(1.0 / row_width)
        nz_vals_cx = w_cx[w_cx != 0.0]
        nz_vals_py = w_py[w_py != 0.0]
        if nz_vals_cx.size > 0:
            if init_type == "uniform":
                ok &= compare_exact(f"layer{idx} uniform bounds cxx",
                                     int(np.abs(nz_vals_cx).max() <= scale + 1e-12), 1)
                ok &= compare_exact(f"layer{idx} uniform bounds py",
                                     int(np.abs(nz_vals_py).max() <= scale + 1e-12), 1)
            mean_cx, mean_py = float(nz_vals_cx.mean()), float(nz_vals_py.mean())
            std_cx, std_py = float(nz_vals_cx.std()), float(nz_vals_py.std())
            # Std estimates get noisy for tiny layers: tolerance = 3 relative
            # standard errors of the sample std, capped at 50%.
            n_nz = int(nz_vals_cx.size)
            std_tol = min(0.5, 3.0 / math.sqrt(2.0 * n_nz)) if n_nz > 1 else 0.5
            ok &= check_close(f"layer{idx} nonzero std", std_cx, std_py, rel_tol=std_tol)
            # Theoretical std: uniform(-a, a) -> a/sqrt(3); normal(0, a) -> a.
            expected_std = scale / math.sqrt(3.0) if init_type == "uniform" else scale
            ok &= check_close(f"layer{idx} std vs theory", std_cx, expected_std, rel_tol=std_tol)
            # Sample means are near zero; compare with a standard-error-based
            # absolute tolerance instead of a relative one.
            se = scale / math.sqrt(max(nz_vals_cx.size, 1))
            mean_ok = abs(mean_cx - mean_py) <= 6.0 * se
            print(f"  [{'OK' if mean_ok else 'FAIL'}] layer{idx} nonzero mean           "
                  f"cxx={mean_cx:.6f} py={mean_py:.6f} (tol {6.0 * se:.6f})")
            ok &= mean_ok

    ok &= compare_exact("total nonzeros", total_nonzeros_cx, total_nonzeros_py)
    return ok


def test_validation(sx, torch, sparse_init_py):
    print("Validation test")
    ok = True
    modules = [torch.nn.Linear(3, 4, dtype=torch.float64)]

    py_raises = False
    try:
        sparse_init_py(modules, 1.0)
    except ValueError:
        py_raises = True
    cx_raises = False
    try:
        sx.sparse_init([sx.Linear(3, 4)], [], 1.0)
    except ValueError:
        cx_raises = True
    print(f"  [{'OK' if py_raises and cx_raises else 'FAIL'}] target_sparsity=1.0 rejected by both")
    ok &= py_raises and cx_raises

    py_raises = False
    try:
        sparse_init_py(modules, -0.1)
    except ValueError:
        py_raises = True
    cx_raises = False
    try:
        sx.sparse_init([sx.Linear(3, 4)], [], -0.1)
    except ValueError:
        cx_raises = True
    print(f"  [{'OK' if py_raises and cx_raises else 'FAIL'}] target_sparsity=-0.1 rejected by both")
    ok &= py_raises and cx_raises

    py_raises = False
    try:
        sparse_init_py(modules, 0.5, type="diag")
    except ValueError:
        py_raises = True
    cx_raises = False
    try:
        sx.sparse_init([sx.Linear(3, 4)], [], 0.5, init_type="diag", seed=0)
    except ValueError:
        cx_raises = True
    print(f"  [{'OK' if py_raises and cx_raises else 'FAIL'}] init_type='diag' rejected by both")
    ok &= py_raises and cx_raises

    # Empty layer list returns an empty allocation on both sides.
    py_empty = sparse_init_py([], 0.5)
    cx_empty = sx.sparse_init([], [], 0.5)
    ok &= compare_exact("empty modules -> {}", len(py_empty), 0)
    ok &= compare_exact("empty layers -> []", len(cx_empty), 0)
    return ok


def main():
    parser = argparse.ArgumentParser(description="Stage 5 sparse_init parity tests vs sparse_init.py")
    parser.add_argument("--streamx_site", type=str,
                        default="/data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages")
    parser.add_argument("--ref_repo", type=str, default="/data/alberta_1_&_2/streaming-drl")
    args = parser.parse_args()

    sx = import_streamx(args.streamx_site)
    torch = torch_mod()
    sys.path.insert(0, args.ref_repo)
    from sparse_init import sparse_init as sparse_init_py

    print(f"streamx core: {sx.core_version()} (float64 core)")

    ok = True
    print("=" * 78)
    # S1: dense StreamQ tower (stream_q.py), prescribed sparsity.
    ok &= run_scenario(sx, torch, sparse_init_py, "S1 dense StreamQ",
                       [(4, 128), (128, 128), (128, 3)], [], 0.95, seed=7)
    # S2: MinAtar StreamQ tower (conv + linears), exercises the dense-promotion path.
    ok &= run_scenario(sx, torch, sparse_init_py, "S2 MinAtar StreamQ",
                       [(1024, 128), (128, 5)], [(4, 16, 3, 1)], 0.95, seed=7)
    # S3: two-tower Stream-AC, normal init.
    ok &= run_scenario(sx, torch, sparse_init_py, "S3 StreamAC normal",
                       [(4, 64), (64, 64), (64, 3), (4, 64), (64, 64), (64, 1)], [], 0.9, seed=11,
                       init_type="normal")
    # S4: high sparsity with min_active cap.
    ok &= run_scenario(sx, torch, sparse_init_py, "S4 min_active cap",
                       [(8, 16), (16, 4)], [], 0.99, seed=3, min_active=4)
    # S5: max_density clamp.
    ok &= run_scenario(sx, torch, sparse_init_py, "S5 max_density clamp",
                       [(2, 4)], [], 0.9, seed=5, max_density=0.5)
    # S6: zero sparsity -> everything dense, no zeros anywhere.
    ok &= run_scenario(sx, torch, sparse_init_py, "S6 sparsity 0",
                       [(3, 4)], [(1, 2, 2, 1)], 0.0, seed=1)
    print("=" * 78)
    ok &= test_validation(sx, torch, sparse_init_py)
    print("=" * 78)

    if not ok:
        print("PARITY FAILED")
        sys.exit(1)
    print("ALL SPARSE_INIT PARITY TESTS PASSED (float64)")


if __name__ == "__main__":
    main()
