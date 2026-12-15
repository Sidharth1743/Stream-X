from ._version import __version__
# Import C++ bindings module built by pybind11_add_module (streamx_core).
# Plain names are float32 (classic control, MinAtar); the "64" suffix is
# float64 (the Atari reference scripts run under torch.float64).
from streamx_core import (
    core_version,
    Tensor, Linear, Conv2d, LayerNorm, LeakyReLU, Softplus, Tanh, Flatten,
    Tensor64, Linear64, Conv2d64, LayerNorm64, LeakyReLU64, Softplus64, Tanh64, Flatten64,
)

__all__ = [
    "__version__",
    "core_version",
    "Tensor", "Linear", "Conv2d", "LayerNorm", "LeakyReLU", "Softplus", "Tanh", "Flatten",
    "Tensor64", "Linear64", "Conv2d64", "LayerNorm64", "LeakyReLU64", "Softplus64", "Tanh64", "Flatten64",
]
