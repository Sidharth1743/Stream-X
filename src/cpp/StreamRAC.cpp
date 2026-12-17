#include "TorchStreamingOps.h"
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

#include <numbers>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using at::Tensor;

using streamx::torch_backend::CheckFloat32;
using streamx::torch_backend::DenseHidden;
using streamx::torch_backend::StreamingOptimizer;

class StreamRAC {
public:
    StreamRAC(std::vector<Tensor> policy, std::vector<Tensor> critic, double lrPolicy,
              double lrValue, double gamma, double lambda, double beta, double entropyCoeff)
        : policy(std::move(policy)), critic(std::move(critic)),
          policyOptimizer(this->policy, lrPolicy, gamma * lambda, beta),
          criticOptimizer(this->critic, lrValue, gamma * lambda, beta),
          gamma(gamma), alpha(entropyCoeff / static_cast<double>(this->policy.at(4).size(0)))
    {
        TORCH_CHECK(this->policy.size() == 8 && this->critic.size() == 6,
                    "Stream-RAC expects four policy and three critic linear layers");
        // The reference discards critic parameter gradients from the policy
        // pass. Detach only the weights; the action remains differentiable.
        criticForPolicy.reserve(this->critic.size());
        for (const auto& parameter : this->critic) {
            criticForPolicy.push_back(parameter.detach());
        }
    }

    Tensor SampleAction(const Tensor& state) const {
        at::NoGradGuard guard;
        return Sample(state).first;
    }

    std::tuple<float, Tensor> Update(const Tensor& state, const Tensor& action, const Tensor& reward,
                                      const Tensor& nextState, bool terminated, bool truncated) {
        CheckFloat32(action);
        CheckFloat32(reward);
        Tensor nextAction, targetQ;
        {
            at::NoGradGuard guard;
            auto [sample, logProb] = Sample(nextState);
            nextAction = std::move(sample);
            auto doneMask = at::scalar_tensor(terminated ? 0.0f : 1.0f, reward.options());
            targetQ = reward + doneMask * gamma * (Q(nextState, nextAction, critic) - alpha * logProb);
        }
        auto [policyAction, logProb] = Sample(state);
        auto policyQ = Q(state, policyAction, criticForPolicy);
        auto objective = policyQ - alpha * logProb;
        torch::autograd::backward({objective});
        policyOptimizer.Step(1.0f, true);
        policyOptimizer.ClearGrad();

        criticOptimizer.ClearGrad();
        auto q = Q(state, action.detach(), critic);
        float delta = (targetQ - q.detach()).item<float>();
        torch::autograd::backward({q});
        criticOptimizer.Step(delta, terminated || truncated);
        criticOptimizer.ClearGrad();
        return {delta, nextAction};
    }

private:
    static Tensor Q(const Tensor& state, const Tensor& action, const std::vector<Tensor>& params) {
        auto hidden = DenseHidden(at::cat({state, action}, -1), params);
        return at::linear(hidden, params[4], params[5]);
    }

    std::pair<Tensor, Tensor> Sample(const Tensor& state) const {
        auto hidden = DenseHidden(state, policy);
        auto mu = at::linear(hidden, policy[4], policy[5]);
        auto scale = at::softplus(at::linear(hidden, policy[6], policy[7]));
        auto pre = mu + at::empty_like(mu).normal_() * scale;
        auto action = pre.tanh();
        auto offset = at::rsub(pre, std::numbers::ln2_v<float>);
        auto logDet = 2.0f * (offset - at::softplus(-2.0f * pre));
        // Keep forward node creation in Python order: it determines the
        // order in which autograd adds the gradients of the shared inputs.
        auto variance = scale.pow(2);
        auto logScale = scale.log();
        auto squaredError = -(pre - mu).pow(2);
        auto logProb = squaredError / (2.0f * variance) - logScale
                     - 0.9189385332046727f;
        auto normalLogProb = logProb.reshape({-1}).sum(-1);
        return {action, normalLogProb - logDet.sum(-1)};
    }

    std::vector<Tensor> policy;
    std::vector<Tensor> critic;
    std::vector<Tensor> criticForPolicy;
    StreamingOptimizer policyOptimizer;
    StreamingOptimizer criticOptimizer;
    float gamma;
    float alpha;
};

} // namespace

PYBIND11_MODULE(streamx_rac, module) {
    namespace py = pybind11;
    py::class_<StreamRAC>(module, "StreamRAC")
        .def(py::init<std::vector<Tensor>, std::vector<Tensor>, double, double, double, double, double, double>())
        .def("sample_action", &StreamRAC::SampleAction)
        .def("update_params", &StreamRAC::Update, py::call_guard<py::gil_scoped_release>());
}
