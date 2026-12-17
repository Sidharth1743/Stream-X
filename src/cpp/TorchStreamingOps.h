// Shared float32 kernels for the Torch-backed streaming agents.
#pragma once

#include <ATen/ATen.h>
#include <ATen/TensorOperators.h>
#include <ATen/core/grad_mode.h>
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace streamx::torch_backend {
using at::Tensor;

// Fuse the passes while keeping a float32 rounding point after each operation
// in the reference optimizer. This translation unit disables FMA contraction.
inline void UpdateContiguous(float* __restrict weights, const float* __restrict grads,
                      float* __restrict traces, float* __restrict maxima,
                      int64_t count, float decay, float beta, float absDelta,
                      float stepSize, bool reset)
{
    for (int64_t i = 0; i < count; ++i) {
        const float trace = traces[i] * decay + grads[i];
        const float decayed = maxima[i] * beta;
        const float candidate = std::abs(trace) * absDelta;
        const float maximum = std::isnan(candidate) ? candidate : std::max(decayed, candidate);
        const float numerator = stepSize * trace;
        const float denominator = maximum + 1e-8f;
        weights[i] += numerator / denominator;
        maxima[i] = maximum;
        traces[i] = reset ? 0.0f : trace;
    }
}

class StreamingOptimizer {
public:
    StreamingOptimizer(std::vector<Tensor> params, double lr, double decay, double beta)
        : params(std::move(params)), lr(lr), decay(decay), beta(beta)
    {
        for (const auto& param : this->params) {
            traces.push_back(at::zeros_like(param));
            maxima.push_back(at::zeros_like(param));
        }
    }

    void ClearGrad() {
        for (auto& param : params) {
            param.mutable_grad() = Tensor();
        }
    }

    void Step(double delta, bool reset) {
        at::NoGradGuard guard;
        const double absDelta = std::abs(delta);
        const double stepSize = lr * delta;
        for (size_t i = 0; i < params.size(); ++i) {
            auto& param = params[i];
            const auto& grad = param.grad();
            if (!grad.defined()) {
                continue;
            }
            auto& trace = traces[i];
            auto& maximum = maxima[i];
            if (param.device().is_cpu() && param.scalar_type() == at::kFloat &&
                param.is_contiguous() && grad.is_contiguous()) {
                UpdateContiguous(param.data_ptr<float>(), grad.const_data_ptr<float>(),
                                 trace.data_ptr<float>(), maximum.data_ptr<float>(),
                                 param.numel(), static_cast<float>(decay), static_cast<float>(beta),
                                 static_cast<float>(absDelta), static_cast<float>(stepSize), reset);
                param.unsafeGetTensorImpl()->bump_version();
                continue;
            }
            trace.mul_(decay).add_(grad);
            maximum.mul_(beta);
            auto candidate = trace.abs().mul_(absDelta);
            at::maximum_out(maximum, maximum, candidate);
            param.addcdiv_(trace, maximum + 1e-8, stepSize);
            if (reset) {
                trace.zero_();
            }
        }
    }

private:
    std::vector<Tensor> params;
    std::vector<Tensor> traces;
    std::vector<Tensor> maxima;
    double lr;
    double decay;
    double beta;
};

inline Tensor DenseHidden(const Tensor& x, const std::vector<Tensor>& params) {
    auto first = at::linear(x, params[0], params[1]);
    auto firstActivation = at::leaky_relu(at::layer_norm(first, {first.size(-1)}));
    auto second = at::linear(firstActivation, params[2], params[3]);
    return at::leaky_relu(at::layer_norm(second, {second.size(-1)}));
}

} // namespace streamx::torch_backend
