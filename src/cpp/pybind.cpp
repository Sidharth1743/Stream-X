#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "Version.h"
#include "StreamXLayers.h"

namespace py = pybind11;
using namespace streamx;

// All bindings are float64 (double): the core runs in double precision
// project-wide (see StreamXLayers.h).

namespace
{
void BindTensor(py::module_& m, const char* name)
{
    py::class_<Tensor>(m, name)
        .def(py::init<std::vector<int64_t>>(), "Create a zero-filled tensor", py::arg("shape"))
        .def(py::init<std::vector<double>, std::vector<int64_t>>(), "Create a tensor from values and a shape",
             py::arg("values"), py::arg("shape"))
        .def_readwrite("values", &Tensor::values)
        .def_readwrite("shape", &Tensor::shape)
        .def("numel", &Tensor::Numel, "Total number of elements")
        .def("zero", &Tensor::Zero, "Fill values with zeros, keeping the shape")
        .def("resize", &Tensor::Resize, "Set the shape and fill with zeros", py::arg("shape"));
}

void BindLinear(py::module_& m, const char* name)
{
    py::class_<Linear>(m, name)
        .def(py::init<int64_t, int64_t>(), "y = x W^T + b, like torch.nn.Linear",
             py::arg("in_features"), py::arg("out_features"))
        .def("set_weight", &Linear::SetWeight, "Set weights, row-major {out, in}", py::arg("weight"))
        .def("set_bias", &Linear::SetBias, "Set biases", py::arg("bias"))
        .def("weight", &Linear::Weight, "Get weights as a flat row-major list")
        .def("bias", &Linear::Bias, "Get biases")
        .def("weight_grad", &Linear::WeightGrad, "Get accumulated weight gradients")
        .def("bias_grad", &Linear::BiasGrad, "Get accumulated bias gradients")
        .def("zero_grad", &Linear::ZeroGrad, "Reset parameter gradients (like optimizer.zero_grad())")
        .def("forward", &Linear::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Linear::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Linear::Output, "The output tensor of the last forward")
        .def("input_grad", &Linear::InputGrad, "The input gradient of the last backward");
}

void BindConv2d(py::module_& m, const char* name)
{
    py::class_<Conv2d>(m, name)
        .def(py::init<int64_t, int64_t, int64_t, int64_t>(),
             "Cross-correlation conv, square kernel, no padding, no dilation (torch.nn.Conv2d)",
             py::arg("in_channels"), py::arg("out_channels"), py::arg("kernel_size"), py::arg("stride"))
        .def("set_weight", &Conv2d::SetWeight, "Set weights, row-major {out_c, in_c, k, k}", py::arg("weight"))
        .def("set_bias", &Conv2d::SetBias, "Set biases", py::arg("bias"))
        .def("weight", &Conv2d::Weight, "Get weights as a flat row-major list")
        .def("bias", &Conv2d::Bias, "Get biases")
        .def("weight_grad", &Conv2d::WeightGrad, "Get accumulated weight gradients")
        .def("bias_grad", &Conv2d::BiasGrad, "Get accumulated bias gradients")
        .def("zero_grad", &Conv2d::ZeroGrad, "Reset parameter gradients")
        .def("forward", &Conv2d::Forward, "Run the layer on a {C, H, W} tensor", py::arg("input"))
        .def("backward", &Conv2d::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Conv2d::Output, "The output tensor of the last forward")
        .def("input_grad", &Conv2d::InputGrad, "The input gradient of the last backward");
}

void BindLayerNorm(py::module_& m, const char* name)
{
    py::class_<LayerNorm>(m, name)
        .def(py::init<double>(), "Whole-tensor layer normalization (elementwise_affine=False)",
             py::arg("eps") = 1e-5)
        .def("zero_grad", &LayerNorm::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &LayerNorm::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &LayerNorm::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &LayerNorm::Output, "The output tensor of the last forward")
        .def("input_grad", &LayerNorm::InputGrad, "The input gradient of the last backward");
}

void BindLeakyReLU(py::module_& m, const char* name)
{
    py::class_<LeakyReLU>(m, name)
        .def(py::init<double>(), "LeakyReLU activation", py::arg("negative_slope") = 0.01)
        .def("zero_grad", &LeakyReLU::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &LeakyReLU::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &LeakyReLU::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &LeakyReLU::Output, "The output tensor of the last forward")
        .def("input_grad", &LeakyReLU::InputGrad, "The input gradient of the last backward");
}

void BindSoftplus(py::module_& m, const char* name)
{
    py::class_<Softplus>(m, name)
        .def(py::init<double, double>(), "Softplus activation (torch.nn.Softplus)",
             py::arg("beta") = 1.0, py::arg("threshold") = 20.0)
        .def("zero_grad", &Softplus::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Softplus::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Softplus::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Softplus::Output, "The output tensor of the last forward")
        .def("input_grad", &Softplus::InputGrad, "The input gradient of the last backward");
}

void BindTanh(py::module_& m, const char* name)
{
    py::class_<Tanh>(m, name)
        .def(py::init<>(), "Elementwise tanh")
        .def("zero_grad", &Tanh::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Tanh::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Tanh::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Tanh::Output, "The output tensor of the last forward")
        .def("input_grad", &Tanh::InputGrad, "The input gradient of the last backward");
}

void BindFlatten(py::module_& m, const char* name)
{
    py::class_<Flatten>(m, name)
        .def(py::init<>(), "Collapse every dimension into one (torch.nn.Flatten(start_dim=0))")
        .def("zero_grad", &Flatten::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Flatten::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Flatten::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Flatten::Output, "The output tensor of the last forward")
        .def("input_grad", &Flatten::InputGrad, "The input gradient of the last backward");
}
} // namespace

PYBIND11_MODULE(streamx_core, m)
{
    m.doc() = "C++ core of the Stream-X streaming deep reinforcement learning algorithms"; // Module docstring

    m.def("core_version", &streamx::core_version,
          "Version of the streamx C++ core");

    // ---- Layers (Stage 3, float64) ----
    BindTensor(m, "Tensor");
    BindLinear(m, "Linear");
    BindConv2d(m, "Conv2d");
    BindLayerNorm(m, "LayerNorm");
    BindLeakyReLU(m, "LeakyReLU");
    BindSoftplus(m, "Softplus");
    BindTanh(m, "Tanh");
    BindFlatten(m, "Flatten");
}
