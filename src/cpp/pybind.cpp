#include <pybind11/pybind11.h>
#include "Version.h"

namespace py = pybind11;

PYBIND11_MODULE(streamx_core, m)
{
    m.doc() = "C++ core of the Stream-X streaming deep reinforcement learning algorithms"; // Module docstring

    // ---- Skeleton placeholder bindings (Stage 3+ adds the real classes) ----
    m.def("core_version", &streamx::core_version,
          "Version of the streamx C++ core");
}
