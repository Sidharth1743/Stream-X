#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "Version.h"
#include "StreamXLayers.h"

namespace py = pybind11;
using namespace streamx;

// Float32 bindings use the plain names (Tensor, Linear, ...); float64
// bindings get a "64" suffix (Tensor64, Linear64, ...) because the Atari
// reference scripts run under torch.float64.

namespace
{
template <typename Scalar>
void BindTensor(py::module_& m, const char* name)
{
    py::class_<Tensor<Scalar>>(m, name)
        .def(py::init<std::vector<int64_t>>(), "Create a zero-filled tensor", py::arg("shape"))
        .def(py::init<std::vector<Scalar>, std::vector<int64_t>>(), "Create a tensor from values and a shape",
             py::arg("values"), py::arg("shape"))
        .def_readwrite("values", &Tensor<Scalar>::values)
        .def_readwrite("shape", &Tensor<Scalar>::shape)
        .def("numel", &Tensor<Scalar>::Numel, "Total number of elements")
        .def("zero", &Tensor<Scalar>::Zero, "Fill values with zeros, keeping the shape")
        .def("resize", &Tensor<Scalar>::Resize, "Set the shape and fill with zeros", py::arg("shape"));
}

template <typename Scalar>
void BindLinear(py::module_& m, const char* name)
{
    py::class_<Linear<Scalar>>(m, name)
        .def(py::init<int64_t, int64_t>(), "y = x W^T + b, like torch.nn.Linear",
             py::arg("in_features"), py::arg("out_features"))
        .def("set_weight", &Linear<Scalar>::SetWeight, "Set weights, row-major {out, in}", py::arg("weight"))
        .def("set_bias", &Linear<Scalar>::SetBias, "Set biases", py::arg("bias"))
        .def("weight", &Linear<Scalar>::Weight, "Get weights as a flat row-major list")
        .def("bias", &Linear<Scalar>::Bias, "Get biases")
        .def("weight_grad", &Linear<Scalar>::WeightGrad, "Get accumulated weight gradients")
        .def("bias_grad", &Linear<Scalar>::BiasGrad, "Get accumulated bias gradients")
        .def("zero_grad", &Linear<Scalar>::ZeroGrad, "Reset parameter gradients (like optimizer.zero_grad())")
        .def("forward", &Linear<Scalar>::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Linear<Scalar>::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Linear<Scalar>::Output, "The output tensor of the last forward")
        .def("input_grad", &Linear<Scalar>::InputGrad, "The input gradient of the last backward");
}

template <typename Scalar>
void BindConv2d(py::module_& m, const char* name)
{
    py::class_<Conv2d<Scalar>>(m, name)
        .def(py::init<int64_t, int64_t, int64_t, int64_t>(),
             "Cross-correlation conv, square kernel, no padding, no dilation (torch.nn.Conv2d)",
             py::arg("in_channels"), py::arg("out_channels"), py::arg("kernel_size"), py::arg("stride"))
        .def("set_weight", &Conv2d<Scalar>::SetWeight, "Set weights, row-major {out_c, in_c, k, k}", py::arg("weight"))
        .def("set_bias", &Conv2d<Scalar>::SetBias, "Set biases", py::arg("bias"))
        .def("weight", &Conv2d<Scalar>::Weight, "Get weights as a flat row-major list")
        .def("bias", &Conv2d<Scalar>::Bias, "Get biases")
        .def("weight_grad", &Conv2d<Scalar>::WeightGrad, "Get accumulated weight gradients")
        .def("bias_grad", &Conv2d<Scalar>::BiasGrad, "Get accumulated bias gradients")
        .def("zero_grad", &Conv2d<Scalar>::ZeroGrad, "Reset parameter gradients")
        .def("forward", &Conv2d<Scalar>::Forward, "Run the layer on a {C, H, W} tensor", py::arg("input"))
        .def("backward", &Conv2d<Scalar>::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Conv2d<Scalar>::Output, "The output tensor of the last forward")
        .def("input_grad", &Conv2d<Scalar>::InputGrad, "The input gradient of the last backward");
}

template <typename Scalar>
void BindLayerNorm(py::module_& m, const char* name)
{
    py::class_<LayerNorm<Scalar>>(m, name)
        .def(py::init<double>(), "Whole-tensor layer normalization (elementwise_affine=False)",
             py::arg("eps") = 1e-5)
        .def("zero_grad", &LayerNorm<Scalar>::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &LayerNorm<Scalar>::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &LayerNorm<Scalar>::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &LayerNorm<Scalar>::Output, "The output tensor of the last forward")
        .def("input_grad", &LayerNorm<Scalar>::InputGrad, "The input gradient of the last backward");
}

template <typename Scalar>
void BindLeakyReLU(py::module_& m, const char* name)
{
    py::class_<LeakyReLU<Scalar>>(m, name)
        .def(py::init<double>(), "LeakyReLU activation", py::arg("negative_slope") = 0.01)
        .def("zero_grad", &LeakyReLU<Scalar>::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &LeakyReLU<Scalar>::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &LeakyReLU<Scalar>::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &LeakyReLU<Scalar>::Output, "The output tensor of the last forward")
        .def("input_grad", &LeakyReLU<Scalar>::InputGrad, "The input gradient of the last backward");
}

template <typename Scalar>
void BindSoftplus(py::module_& m, const char* name)
{
    py::class_<Softplus<Scalar>>(m, name)
        .def(py::init<double, double>(), "Softplus activation (torch.nn.Softplus)",
             py::arg("beta") = 1.0, py::arg("threshold") = 20.0)
        .def("zero_grad", &Softplus<Scalar>::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Softplus<Scalar>::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Softplus<Scalar>::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Softplus<Scalar>::Output, "The output tensor of the last forward")
        .def("input_grad", &Softplus<Scalar>::InputGrad, "The input gradient of the last backward");
}

template <typename Scalar>
void BindTanh(py::module_& m, const char* name)
{
    py::class_<Tanh<Scalar>>(m, name)
        .def(py::init<>(), "Elementwise tanh")
        .def("zero_grad", &Tanh<Scalar>::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Tanh<Scalar>::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Tanh<Scalar>::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Tanh<Scalar>::Output, "The output tensor of the last forward")
        .def("input_grad", &Tanh<Scalar>::InputGrad, "The input gradient of the last backward");
}

template <typename Scalar>
void BindFlatten(py::module_& m, const char* name)
{
    py::class_<Flatten<Scalar>>(m, name)
        .def(py::init<>(), "Collapse every dimension into one (torch.nn.Flatten(start_dim=0))")
        .def("zero_grad", &Flatten<Scalar>::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Flatten<Scalar>::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Flatten<Scalar>::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Flatten<Scalar>::Output, "The output tensor of the last forward")
        .def("input_grad", &Flatten<Scalar>::InputGrad, "The input gradient of the last backward");
}
} // namespace

PYBIND11_MODULE(streamx_core, m)
{
    m.doc() = "C++ core of the Stream-X streaming deep reinforcement learning algorithms"; // Module docstring

    m.def("core_version", &streamx::core_version,
          "Version of the streamx C++ core");

    // ---- Layers (Stage 3) ----
    BindTensor<float>(m, "Tensor");
    BindLinear<float>(m, "Linear");
    BindConv2d<float>(m, "Conv2d");
    BindLayerNorm<float>(m, "LayerNorm");
    BindLeakyReLU<float>(m, "LeakyReLU");
    BindSoftplus<float>(m, "Softplus");
    BindTanh<float>(m, "Tanh");
    BindFlatten<float>(m, "Flatten");

    BindTensor<double>(m, "Tensor64");
    BindLinear<double>(m, "Linear64");
    BindConv2d<double>(m, "Conv2d64");
    BindLayerNorm<double>(m, "LayerNorm64");
    BindLeakyReLU<double>(m, "LeakyReLU64");
    BindSoftplus<double>(m, "Softplus64");
    BindTanh<double>(m, "Tanh64");
    BindFlatten<double>(m, "Flatten64");
}
