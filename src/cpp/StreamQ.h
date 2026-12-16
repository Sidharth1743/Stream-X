//
// Stream-X: Stream-Q (converted from stream_q.py, dense/classic-control
// variant). End-to-end agent: sparse-initialized MLP tower + LayerNorm +
// LeakyReLU, StreamingOptimizer, linear epsilon schedule with the
// non-greedy trace-reset rule.
//
// Mirrors the reference exactly:
//   - q(x): Linear -> LN -> LeakyReLU -> Linear -> LN -> LeakyReLU -> Linear
//   - sample_action: time_step += 1; epsilon = max(slope * t + start, target)
//     with slope = (target - start) / (exploration_fraction * total_steps);
//     explore with probability epsilon; when exploring, if the random action
//     EQUALS the greedy action it is returned with is_nongreedy = False
//     (the trace reset depends on action identity, not on the explore roll).
//   - update_params: reset = terminated or truncated or is_nongreedy;
//     done_mask = terminated ? 0 : 1;
//     delta = r + gamma * max Q(s') * done_mask - Q(s)[a];
//     zero_grad, backward from Q(s)[a], step(delta, reset).
//   - sparse_init(self.modules(), target_sparsity) runs in the constructor,
//     like the reference (seed omitted -> random).
//
// The internal RNG (mt19937_64) drives only the exploration draws; for
// deterministic parity testing inject weights via SetFlatParams and drive
// actions externally.
//
// Precision: double (float64); see StreamXLayers.h.
//

#ifndef STREAMX_STREAM_Q_H
#define STREAMX_STREAM_Q_H

#include "SparseInit.h"
#include "StreamXLayers.h"
#include "StreamingOptimizer.h"

#include <cstdint>
#include <optional>
#include <random>
#include <utility>
#include <vector>

namespace streamx
{

class StreamQ
{
public:
    StreamQ(int64_t nObsInit, int64_t nActionsInit, int64_t hiddenSizeInit,
            double lrInit, double gammaInit, double lamdaInit, double betaInit,
            double epsilonTargetInit, double epsilonStartInit, double explorationFractionInit,
            int64_t totalStepsInit, double targetSparsityInit,
            std::optional<uint64_t> seedInit = std::nullopt);

    Tensor Q(const Tensor& s);
    // Returns {action, is_nongreedy}.
    std::pair<int64_t, bool> SampleAction(const Tensor& s);
    // One learning step; returns delta.
    double UpdateParams(const Tensor& s, int64_t a, double r, const Tensor& sPrime,
                        bool terminated, bool truncated, bool isNongreedy);

    double Epsilon() const;
    int64_t TimeStep() const;
    int64_t NActions() const;

    // Flat parameter snapshot / injection in registration order
    // [lin1.w, lin1.b, lin2.w, lin2.b, head.w, head.b] (parity testing).
    std::vector<double> FlatParams();
    void SetFlatParams(const std::vector<double>& valuesInit);

private:
    const Tensor& Forward(const Tensor& s);

    int64_t nObs;
    int64_t nActions;
    int64_t hiddenSize;
    double gamma;
    double epsilonTarget;
    double epsilonStart;
    double epsilon;
    double explorationFraction;
    int64_t totalSteps;
    int64_t timeStep;

    Linear lin1;
    Linear lin2;
    Linear head;
    LayerNorm ln1;
    LayerNorm ln2;
    LeakyReLU act1;
    LeakyReLU act2;
    bool forwardValid = false;
    Tensor gradHead;
    StreamingOptimizer optimizer;
    std::mt19937_64 rng;
};

} // namespace streamx

#endif // STREAMX_STREAM_Q_H
