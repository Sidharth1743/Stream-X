# Stream-X (C++)

C++ implementation of the Stream-X streaming deep reinforcement learning algorithms
from [streaming-drl](https://github.com/mohmdelsayed/streaming-drl)
(_Streaming Deep Reinforcement Learning Finally Works_, Elsayed et al., 2026),
packaged like [SwiftTD](https://github.com/khurramjaved96/SwiftTD):
a dependency-free C++ core with thin pybind11 bindings, built with
scikit-build-core.

The C++ core implements the networks, optimizers, and learning algorithms.
Environments (gymnasium / MinAtar / Atari) remain on the Python side; the
Python driver calls into the compiled core each time step.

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

| Stage | Component                                                                                                     | Status                                                                               |
| ----- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| 1     | Understand both codebases                                                                                     | done                                                                                 |
| 2     | Repo skeleton (this)                                                                                          | done                                                                                 |
| 3     | Layers: Tensor, Linear, Conv2d, LayerNorm, LeakyReLU, Softplus, Tanh, Flatten (manual backward, float64-only) | **done — parity vs torch at machine precision**                                      |
| 4     | StreamingOptimizer (+ BoundedOptimizer)                                                                       | **done — parity vs optimizer.py, bit-exact states**                                  |
| 5     | sparse_init (ERK)                                                                                             | **done — allocation matches exactly, value distributions verified**                  |
| 6     | NormalizeObservation / ScaleReward                                                                            | **done — exact vs float64 reference formulas, float32 reference within noise**       |
| 7     | **Stream-Q end-to-end (CartPole)**                                                                            | **done — 3000-step parity at 1e-16; AVX2-packed + fused build verified; native CartPole byte-identical to gymnasium; multi-env SPS gains +23–39%** |
| 8     | Stream-SARSA                                                                                                  | pending                                                                              |
| 9     | Stream-TD                                                                                                     | pending                                                                              |
| 10    | Stream-AC discrete                                                                                            | pending                                                                              |
| 11    | Stream-AC continuous                                                                                          | pending                                                                              |
| 12    | Stream-RAC                                                                                                    | pending                                                                              |
| 13    | MinAtar variants                                                                                              | pending                                                                              |
| 14    | Atari variant (float64)                                                                                       | pending                                                                              |
| 15    | Drivers + pickle output compatibility + compare_prediction                                                    | pending                                                                              |

Each stage is converted one at a time and validated against the Python
reference before moving on.

## Parity & performance (Stage 7)

Test suites in `tests/` (run with the streaming-drl venv python, passing
`--streamx_site .../.venv/lib/python3.11/site-packages` and, where needed,
`--ref_repo .../streaming-drl`):

- `parity_layers.py` — every layer fwd/bwd vs torch autograd, both reference towers
- `parity_optimizer.py` — optimizers vs `optimizer.py`, bit-exact states
- `parity_sparse_init.py` — ERK allocation exact, distributions verified
- `parity_transforms.py` — obs/reward transforms exact
- `parity_stream_q.py` — 3000-step agent parity (q, delta, params ~1e-16)
- `parity_cartpole_native.py` — native C++ CartPole vs gymnasium: byte-identical
  trajectories (returns + termination steps) over 20k steps

SPS, best of 3, 5000 steps (float64 core, gymnasium python loop via
`examples/run_stream_q_cartpole.py`):

| env | pre-optimization | optimized | gain |
|---|---|---|---|
| CartPole-v1 | 15,171 | 21,148 | +39% |
| CartPole-v0 | 15,015 | 19,762 | +32% |
| MountainCar-v0 | 14,813 | 20,364 | +37% |
| Acrobot-v1 | 8,938 | 11,022 | +23% |

`--native` (C++ CartPole environment, CartPole-v1 headless only): ~31.5k SPS
at 60k steps, byte-identical results to the gymnasium path. Agent-only
throughput is ~27–30k SPS and flat across observation dims 2–8. The gains
are general (agent-side packed forward + fused backward + forward
memoization); the extra CartPole jump comes from the native environment.

## License

Distributed under the same terms as the upstream streaming-drl repository
(CC BY-NC 4.0).
