"""Quick sanity check of the streamx skeleton and Stage 3 layers.

Run with:  python examples/demo.py
"""

import streamx

print("streamx python package:", streamx.__version__)
print("streamx C++ core:       ", streamx.core_version())

# Linear layer forward/backward demo.
lin = streamx.Linear(3, 2)
lin.set_weight([1.0, 0.5, -0.5, 2.0, -1.0, 0.25])  # {out=2, in=3} row-major
lin.set_bias([0.1, -0.1])

x = streamx.Tensor([1.0, -2.0, 0.5], [3])
lin.forward(x)
g = streamx.Tensor([1.0, 0.0], [2])
lin.backward(g)

print("Linear forward:", [round(v, 6) for v in lin.output().values])
print("Linear input_grad:", [round(v, 6) for v in lin.input_grad().values])

# StreamingOptimizer demo: one bounded update on the layer's parameters.
opt = streamx.StreamingOptimizer(lr=0.01, gamma=0.99, lamda=0.8, beta=0.999)
opt.add_layer(lin)  # registers weight + bias; the layer must outlive the optimizer
opt.step(delta=1.0, reset=False)
print("StreamingOptimizer weight after one step:", [round(v, 6) for v in opt.param(0)])

