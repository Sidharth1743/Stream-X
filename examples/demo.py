"""Quick sanity check of the streamx skeleton.

Run with:  python examples/demo.py
"""

import streamx

print("streamx python package:", streamx.__version__)
print("streamx C++ core:       ", streamx.core_version())
