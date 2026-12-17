// Float32 port of the dense building blocks and TD(lambda) update in stream_td.py.
#include "StreamTD.h"
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace streamx::torch_backend {

StreamTD::StreamTD(std::vector<Tensor> params, double lr, double gamma, double lambda, double beta)
    : params(std::move(params)), optimizer(this->params, lr, gamma * lambda, beta), gamma(gamma)
{
    TORCH_CHECK(this->params.size() == 6, "Stream-TD expects three linear layers");
}

Tensor StreamTD::Value(const Tensor& state) const
{
    return at::linear(DenseHidden(state, params), params[4], params[5]);
}

float StreamTD::Update(const Tensor& state, const Tensor& reward, const Tensor& nextState,
                        bool terminated, bool truncated)
{
    // The reference selects the scalar value before differentiating.
    CheckFloat32(reward);
    const auto value = Value(state).select(0, 0);
    float delta;
    {
        at::NoGradGuard guard;
        const auto nextValue = Value(nextState).select(0, 0);
        const auto doneMask = at::scalar_tensor(terminated ? 0.0f : 1.0f, reward.options());
        const auto target = reward + gamma * nextValue * doneMask;
        delta = (target - value).item<float>();
    }
    optimizer.ClearGrad();
    torch::autograd::backward({value});
    optimizer.Step(delta, terminated || truncated);
    return delta;
}

} // namespace streamx::torch_backend

PYBIND11_MODULE(streamx_td, module)
{
    namespace py = pybind11;
    using streamx::torch_backend::StreamTD;
    py::class_<StreamTD>(module, "StreamTD")
        .def(py::init<std::vector<at::Tensor>, double, double, double, double>())
        .def("v", &StreamTD::Value)
        .def("update_params", &StreamTD::Update, py::call_guard<py::gil_scoped_release>());
}
