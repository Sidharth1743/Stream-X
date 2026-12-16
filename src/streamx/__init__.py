from ._version import __version__
# Import C++ bindings module built by pybind11_add_module (streamx_core).
# The core runs in float64 (double) project-wide.
from streamx_core import (
    core_version,
    Tensor, Linear, Conv2d, LayerNorm, LeakyReLU, Softplus, Tanh, Flatten,
    StreamingOptimizer, BoundedOptimizer,
    sparse_init,
    SampleMeanStd, NormalizeObservation, ScaleReward,
    StreamQ, StreamSARSA,
)

__all__ = [
    "__version__",
    "core_version",
    "Tensor", "Linear", "Conv2d", "LayerNorm", "LeakyReLU", "Softplus", "Tanh", "Flatten",
    "StreamingOptimizer", "BoundedOptimizer",
    "sparse_init",
    "SampleMeanStd", "NormalizeObservation", "ScaleReward",
    "StreamQ", "StreamSARSA",
]
