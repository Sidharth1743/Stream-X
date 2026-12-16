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

## License

Distributed under the Apache License 2.0. See `LICENSE` for details.
Note: the upstream streaming-drl repository is distributed under
CC BY-NC 4.0; this C++ conversion is an independent re-implementation.
