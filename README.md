# Stream-X (C++)

C++ implementation of the Stream-X streaming deep reinforcement learning algorithms
from [streaming-drl](https://github.com/mohmdelsayed/streaming-drl)
(*Streaming Deep Reinforcement Learning Finally Works*, Elsayed et al., 2026),
packaged like [SwiftTD](https://github.com/khurramjaved96/SwiftTD):
a dependency-free C++ core with thin pybind11 bindings, built with
scikit-build-core.

The C++ core implements the networks, optimizers, and learning algorithms.
Environments (gymnasium / MinAtar / Atari) remain on the Python side; the
Python driver calls into the compiled core each time step.

**Precision**: the core runs in **float64 (double) only**. The Atari
reference scripts already run under `torch.float64`; the classic-control and
MinAtar scripts use `torch.float32` but are algorithmically identical, so
float64 gives machine-precision parity everywhere and much tighter test
gates.

## Layout

```
streamx/
├── CMakeLists.txt          # C++23, -O3, static core lib + pybind11 module
├── pyproject.toml          # scikit-build-core packaging
├── src/cpp/                # C++ core (streamx_cpp) + pybind.cpp (streamx_core)
├── src/streamx/            # Python wrapper package
├── examples/               # usage demos
└── tests/                  # parity tests vs the Python reference (Stage 3+)
```

## Build & install

```bash
cd streamx
uv venv --python 3.11
uv pip install .
python examples/demo.py
```

## Conversion stages

| Stage | Component | Status |
|---|---|---|
| 1 | Understand both codebases | done |
| 2 | Repo skeleton (this) | done |
| 3 | Layers: Tensor, Linear, Conv2d, LayerNorm, LeakyReLU, Softplus, Tanh, Flatten (manual backward, float64-only) | **done — parity vs torch at machine precision** |
| 4 | StreamingOptimizer (+ BoundedOptimizer) | **done — parity vs optimizer.py, bit-exact states** |
| 5 | sparse_init (ERK) | **done — allocation matches exactly, value distributions verified** |
| 6 | NormalizeObservation / ScaleReward | **done — exact vs float64 reference formulas, float32 reference within noise** |
| 7 | **Stream-Q end-to-end (CartPole)** | **done — 3000-step parity at 1e-16, ~23× faster than reference (≈15k vs ≈0.6k SPS)** |
| 8 | Stream-SARSA | pending |
| 9 | Stream-TD | pending |
| 10 | Stream-AC discrete | pending |
| 11 | Stream-AC continuous | pending |
| 12 | Stream-RAC | pending |
| 13 | MinAtar variants | pending |
| 14 | Atari variant (float64) | pending |
| 15 | Drivers + pickle output compatibility + compare_prediction | pending |

Each stage is converted one at a time and validated against the Python
reference before moving on.

### Parity tests (Stage 3)

Run with the streaming-drl venv python (it has torch; both venvs are
CPython 3.11 so the compiled extension is loaded from the streamx venv's
site-packages):

```bash
/data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_layers.py \
    --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages
```

Checks every layer forward/backward against the exact torch module used by
the reference scripts — both sides in float64, so results must match to
machine precision (~1e-15) — including the three exact network towers from
stream_q.py / stream_q_minatar.py / stream_q_atari.py.

### Optimizer parity tests (Stage 4)

```bash
/data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_optimizer.py \
    --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages \
    --ref_repo /data/alberta_1_&_2/streaming-drl
```

Feeds identical grad/delta/reset sequences to the C++ and Python
`StreamingOptimizer` (both prescribed and variant configs) and
`BoundedOptimizer`, comparing every parameter after every step plus final
traces / max_v / exp_avg / step counters and constructor validation errors.

### Sparse-init parity tests (Stage 5)

```bash
/data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_sparse_init.py \
    --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages \
    --ref_repo /data/alberta_1_&_2/streaming-drl
```

The ERK sparsity allocation is deterministic and must match exactly; per-row
zero counts, totals, and biases are compared exactly, and the drawn values
are checked against the reference distributions (RNGs differ by design).

### Transform parity tests (Stage 6)

```bash
/data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_transforms.py \
    --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages \
    --ref_repo /data/alberta_1_&_2/streaming-drl
```

`SampleMeanStd`, `NormalizeObservation` (dense + Atari-style `shared_axis`
per-frame stats), and `ScaleReward` are compared exactly against float64
re-implementations of the reference formulas, and within float32 noise
against the actual reference classes driven through gymnasium Box spaces.

### Stream-Q parity tests (Stage 7)

```bash
/data/alberta_1_&_2/streaming-drl/.venv/bin/python tests/parity_stream_q.py \
    --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages \
    --ref_repo /data/alberta_1_&_2/streaming-drl
```

Drives the C++ agent and a float64 torch replica of `stream_q.py` with one
shared decision stream for 3000 steps: per-step q-value parity, delta parity,
and parameter-snapshot parity (held at machine precision throughout), plus
unit tests for the epsilon schedule, the is_nongreedy rule, seeded
determinism, and validation.

### CartPole driver (Stage 7)

```bash
/data/alberta_1_&_2/streaming-drl/.venv/bin/python examples/run_stream_q_cartpole.py \
    --streamx_site /data/alberta_1_&_2/streamx/.venv/lib/python3.11/site-packages \
    --total_steps 5000
```

Mirrors `stream_q.py`'s main loop on the C++ agent (same wrapping, same loop
order, same debug prints, same pickle output format — the reference
`plot.py` works unchanged on C++ runs). Reference point: ~16,000 SPS vs
~640 SPS for the torch reference (~25x faster).

> Build note: after changing CMakeLists or toolchain/system updates, do a
> clean rebuild (`rm -rf build && uv pip install --reinstall .`) — a stale
> incremental CMake cache can silently halve throughput.

## Audit (Stages 2–7)

Full audit against the reference: every component verified logically
identical, float32 fully eliminated from the core.

| Component | Evidence |
|---|---|
| Layers (Linear, Conv2d, LayerNorm, LeakyReLU, Softplus, Tanh, Flatten) | fwd+bwd parity vs torch autograd at ~1e-15, incl. the three exact reference towers |
| StreamingOptimizer / BoundedOptimizer | 1010 checks: bit-exact params after every step, bit-exact internal state, identical validation messages |
| sparse_init (ERK) | allocation exact, per-row zero counts / totals / biases identical |
| Transforms (SampleMeanStd, NormalizeObservation, ScaleReward) | exact vs float64 reference formulas incl. shared-axis stats; float32 reference within noise |
| StreamQ agent | 3000-step parity: q values, deltas, params at ~1e-16; schedule + is_nongreedy rule unit-tested |
| Error strings / defaults | grep-audited against the reference — identical |
| float32 scan | zero non-double floats in the C++ core; driver upcasts gym float32 obs losslessly; remaining float32 exists only inside test harnesses that intentionally emulate the float32 reference |

## License

Distributed under the same terms as the upstream streaming-drl repository
(CC BY-NC 4.0).
