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

This project's original code is licensed under the **Apache License 2.0**
(see `LICENSE`, `NOTICE`).

It is a C++ conversion of the upstream
[streaming-drl](https://github.com/mohmdelsayed/streaming-drl) reference
implementation (Elsayed, Lupu, Vasan, Mahmood — arXiv:2410.14606), whose
material is licensed **CC BY-NC 4.0**; that license continues to govern the
upstream-derived material, so use of this conversion remains
**noncommercial** with attribution to the upstream authors. See `NOTICE`
for the full attribution and terms.
