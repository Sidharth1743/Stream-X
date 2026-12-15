from ._version import __version__
# Import C++ bindings module built by pybind11_add_module (streamx_core)
from streamx_core import core_version

__all__ = ["__version__", "core_version"]
