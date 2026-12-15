//
// Stream-X: C++ core library.
// Skeleton placeholder — proves the static-library -> pybind -> Python pipeline.
// Stage 3 replaces this with the real components (layers, optimizer, ...).
//

#ifndef STREAMX_VERSION_H
#define STREAMX_VERSION_H

namespace streamx
{
// Compile-time core version, independent of the Python package version.
const char* core_version();
}

#endif // STREAMX_VERSION_H
