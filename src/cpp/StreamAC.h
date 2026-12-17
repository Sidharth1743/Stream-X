// Float32 port of the dense discrete and continuous Stream-AC reference agents.
#pragma once

#include "TorchStreamingOps.h"

namespace streamx::torch_backend {

class StreamAC {
public:
    StreamAC(std::vector<Tensor> policy, std::vector<Tensor> critic, bool continuous,
             double lrPolicy, double lrValue, double gamma, double lambda, double beta);

    Tensor SampleAction(const Tensor& state) const;
    double Update(const Tensor& state, const Tensor& action, const Tensor& reward,
                  const Tensor& nextState, bool terminated, bool truncated, double entropyCoeff);

private:
    Tensor Value(const Tensor& state) const;
    Tensor CategoryProbabilities(const Tensor& hidden) const;
    Tensor CategoryObjective(const Tensor& hidden, const Tensor& action,
                             double entropyCoeff, double sign) const;
    std::pair<Tensor, Tensor> NormalParameters(const Tensor& hidden) const;
    Tensor NormalObjective(const Tensor& hidden, const Tensor& action,
                           double entropyCoeff, double sign) const;

    std::vector<Tensor> policy;
    std::vector<Tensor> critic;
    StreamingOptimizer policyOptimizer;
    StreamingOptimizer valueOptimizer;
    bool continuous;
    double gamma;
};

} // namespace streamx::torch_backend
