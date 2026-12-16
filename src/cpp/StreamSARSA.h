//
// Stream-X: Stream-SARSA (converted from stream_sarsa.py, dense
// classic-control variant). Same Stream-X tower and optimizer as StreamQ;
// the algorithmic differences are:
//
//   - sample_action: time_step += 1; epsilon = max(slope * t + start,
//     target); explore with probability epsilon and return a purely random
//     action (NO q-values computed in the explore branch, unlike StreamQ);
//     otherwise return argmax q(s). There is no is_nongreedy concept.
//   - update_params: reset = terminated or truncated;
//     done_mask = terminated ? 0 : 1;
//     delta = r + gamma * q(s')[a'] * done_mask - q(s)[a];
//     zero_grad, backward from q(s)[a], step(delta, reset).
//   - On termination the caller passes a_prime = 0 (masked by done_mask).
//
// Uses the same packed-forward + fused backward+step optimization as StreamQ
// (lin2 only, when the dimensions conform and AVX2 is available).
//
// Precision: double (float64); see StreamXLayers.h.
//

#ifndef STREAMX_STREAM_SARSA_H
#define STREAMX_STREAM_SARSA_H

#include "SparseInit.h"
#include "StreamXLayers.h"
#include "StreamingOptimizer.h"

#include <cstdint>
#include <optional>
#include <random>
#include <vector>

namespace streamx
{

class StreamSARSA
{
public:
    StreamSARSA(int64_t nObsInit, int64_t nActionsInit, int64_t hiddenSizeInit,
                double lrInit, double gammaInit, double lamdaInit, double betaInit,
                double epsilonTargetInit, double epsilonStartInit, double explorationFractionInit,
                int64_t totalStepsInit, double targetSparsityInit,
                std::optional<uint64_t> seedInit = std::nullopt);

    Tensor Q(const Tensor& s);
    int64_t SampleAction(const Tensor& s);
    // One learning step; returns delta.
    double UpdateParams(const Tensor& s, int64_t a, double r, const Tensor& sPrime, int64_t aPrime,
                        bool terminated, bool truncated);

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

#endif // STREAMX_STREAM_SARSA_H
