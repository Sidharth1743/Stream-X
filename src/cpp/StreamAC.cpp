// Float32 port of the dense discrete and continuous Stream-AC reference agents.
#include "StreamAC.h"
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

#include <limits>
#include <numbers>

namespace streamx::torch_backend {

StreamAC::StreamAC(std::vector<Tensor> policy, std::vector<Tensor> critic, bool continuous,
                   double lrPolicy, double lrValue, double gamma, double lambda, double beta)
    : policy(std::move(policy)), critic(std::move(critic)),
      policyOptimizer(this->policy, lrPolicy, gamma * lambda, beta),
      valueOptimizer(this->critic, lrValue, gamma * lambda, beta),
      continuous(continuous), gamma(gamma)
{
    TORCH_CHECK(this->policy.size() == (continuous ? 8 : 6) && this->critic.size() == 6,
                "Stream-AC received the wrong number of actor or critic parameters");
}

Tensor StreamAC::SampleAction(const Tensor& state) const
{
    at::NoGradGuard guard;
    const auto hidden = DenseHidden(state, policy);
    if (continuous) {
        const auto [mean, scale] = NormalParameters(hidden);
        return at::normal(mean, scale);
    }
    const auto probs = CategoryProbabilities(hidden);
    return at::multinomial(probs.reshape({1, -1}), 1, true).reshape({});
}

double StreamAC::Update(const Tensor& state, const Tensor& action, const Tensor& reward,
                        const Tensor& nextState, bool terminated, bool truncated, double entropyCoeff)
{
    const auto value = Value(state);
    double delta;
    {
        at::NoGradGuard guard;
        const auto nextValue = Value(nextState);
        const auto doneMask = at::scalar_tensor(terminated ? 0.0 : 1.0, reward.options());
        const auto target = reward + gamma * nextValue * doneMask;
        delta = (target - value).item<double>();
    }
    const double sign = (delta > 0.0) - (delta < 0.0);
    const auto hidden = DenseHidden(state, policy);
    const auto objective = continuous ? NormalObjective(hidden, action, entropyCoeff, sign)
                                      : CategoryObjective(hidden, action, entropyCoeff, sign);
    valueOptimizer.ClearGrad();
    policyOptimizer.ClearGrad();
    // Actor and value parameters are disjoint; sharing the autograd dispatch
    // leaves each graph's gradient accumulation in its original order.
    torch::autograd::backward({value, objective});
    policyOptimizer.Step(delta, terminated || truncated);
    valueOptimizer.Step(delta, terminated || truncated);
    return delta;
}

Tensor StreamAC::Value(const Tensor& state) const
{
    return at::linear(DenseHidden(state, critic), critic[4], critic[5]);
}

Tensor StreamAC::CategoryProbabilities(const Tensor& hidden) const
{
    const auto probs = at::softmax(at::linear(hidden, policy[4], policy[5]), -1);
    // Categorical(probs=...) normalizes even when given softmax output.
    return probs / probs.sum(-1, true);
}

Tensor StreamAC::CategoryObjective(const Tensor& hidden, const Tensor& action,
                                   double entropyCoeff, double sign) const
{
    const auto probs = CategoryProbabilities(hidden);
    constexpr auto eps = std::numeric_limits<float>::epsilon();
    const auto logits = probs.clamp(eps, 1.0f - eps).log();
    const auto logProb = logits.gather(-1, action.to(at::kLong).reshape({1})).squeeze(-1).sum();
    const auto entropy = -(logits.clamp_min(std::numeric_limits<float>::lowest()) * probs).sum(-1);
    return logProb + entropyCoeff * entropy.sum() * sign;
}

std::pair<Tensor, Tensor> StreamAC::NormalParameters(const Tensor& hidden) const
{
    const auto mean = at::linear(hidden, policy[4], policy[5]);
    const auto scale = at::softplus(at::linear(hidden, policy[6], policy[7]));
    return {mean, scale};
}

Tensor StreamAC::NormalObjective(const Tensor& hidden, const Tensor& action,
                                 double entropyCoeff, double sign) const
{
    const auto [mean, scale] = NormalParameters(hidden);
    const auto variance = scale.pow(2);
    const auto logScale = scale.log();
    const auto squaredError = -(action - mean).pow(2);
    constexpr double twoPi = 2.0 * std::numbers::pi;
    const auto logProb = (squaredError / (2.0 * variance) - logScale - std::log(std::sqrt(twoPi))).sum();
    const auto entropy = (0.5 + 0.5 * std::log(twoPi)) + scale.log();
    return logProb + entropyCoeff * entropy.sum() * sign;
}

} // namespace streamx::torch_backend

PYBIND11_MODULE(streamx_ac, module)
{
    namespace py = pybind11;
    using at::Tensor;
    using streamx::torch_backend::StreamAC;
    py::class_<StreamAC>(module, "StreamAC")
        .def(py::init<std::vector<Tensor>, std::vector<Tensor>, bool, double, double, double, double, double>())
        .def("sample_action", &StreamAC::SampleAction)
        .def("update_params", &StreamAC::Update, py::call_guard<py::gil_scoped_release>());
}
