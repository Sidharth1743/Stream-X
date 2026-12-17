// Float32 port of the dense Stream-TD reference agent.
#pragma once

#include "TorchStreamingOps.h"

namespace streamx::torch_backend {

class StreamTD {
public:
    StreamTD(std::vector<Tensor> params, double lr, double gamma, double lambda, double beta);

    Tensor Value(const Tensor& state) const;
    double Update(const Tensor& state, const Tensor& reward, const Tensor& nextState,
                  bool terminated, bool truncated);

private:
    std::vector<Tensor> params;
    StreamingOptimizer optimizer;
    double gamma;
};

} // namespace streamx::torch_backend
