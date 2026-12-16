//
// Stream-X: streaming optimizers (converted from optimizer.py).
//
// StreamingOptimizer is the optimizer used by every Stream-X experiment
// script: a bounded, per-element update with an eligibility trace per
// parameter tensor. Per step (exactly as in the reference):
//
//   trace_decay = gamma * lamda
//   step_size   = lr * delta
//   e           = e * trace_decay + grad
//   max_v       = max(max_v * beta, |e| * |delta|)
//   p          += step_size * e / (max_v + eps)
//   if reset: e = 0
//
// State (e, max_v) starts at zero, matching the lazy torch.zeros_like
// initialization in the reference. Parameter gradients accumulate in the
// layers (autograd semantics); ZeroGrad() is the optimizer.zero_grad()
// equivalent. reset=True zeroes the traces AFTER the update, exactly like
// the reference (the current step still uses the trace).
//
// BoundedOptimizer is also defined in optimizer.py (unused by the
// experiment scripts, ported for a faithful conversion): an Adam-like
// update whose second moment is replaced by a running max of the
// bias-corrected first moment:
//
//   step      += 1
//   exp_avg    = beta1 * exp_avg + (1 - beta1) * grad
//   corrected  = exp_avg / (1 - beta1^step)
//   max_v      = max(beta2 * max_v, |corrected|)
//   p         -= lr * corrected / (max_v + eps)
//
// The optimizers hold raw views of the layers' parameter/gradient tensors:
// registered layers must outlive the optimizer.
//
// Precision: double (float64) throughout; see StreamXLayers.h.
//

#ifndef STREAMX_OPTIMIZER_H
#define STREAMX_OPTIMIZER_H

#include "StreamXLayers.h"

#include <cstdint>
#include <vector>

namespace streamx
{

class StreamingOptimizer
{
public:
    StreamingOptimizer(double lrInit, double gammaInit, double lamdaInit, double betaInit, double epsInit = 1e-8);

    // Register the weight and bias tensors of a layer, in that order, like
    // passing the layer's parameters to the torch optimizer.
    void AddLayer(Linear* layer);
    void AddLayer(Conv2d* layer);

    void ZeroGrad();                          // optimizer.zero_grad() equivalent
    void Step(double deltaInit = 1.0, bool reset = false);

    // Driver/test helpers (mirror p.grad = ..., p, and optimizer.state[p]).
    void SetGrad(int64_t index, const std::vector<double>& valuesInit);
    std::vector<double> Param(int64_t index) const;
    std::vector<double> Trace(int64_t index) const;
    std::vector<double> MaxV(int64_t index) const;
    int64_t NumParams() const;

private:
    friend class StreamQ;
    friend class StreamSARSA;
    void BackwardAndStepLinear(Linear& layer, const Tensor& gradOutput, size_t paramIndex,
                               double delta, bool reset);
    void StepExcept(double delta, bool reset, const Linear* updatedLayer);

    struct ParamState
    {
        Tensor* values; // registered parameter tensor (owned by its layer)
        Tensor* grads;  // registered gradient tensor (owned by its layer)
        Tensor trace;   // eligibility_trace state
        Tensor maxV;    // max_v state
    };

    void Register(Tensor* valuesInit, Tensor* gradsInit);

    double lr;
    double gamma;
    double lamda;
    double beta;
    double eps;
    std::vector<ParamState> params;
};

class BoundedOptimizer
{
public:
    BoundedOptimizer(double lrInit, double beta1Init, double beta2Init, double epsInit = 1e-8);

    void AddLayer(Linear* layer);
    void AddLayer(Conv2d* layer);

    void ZeroGrad();
    void Step();

    // Driver/test helpers.
    void SetGrad(int64_t index, const std::vector<double>& valuesInit);
    std::vector<double> Param(int64_t index) const;
    std::vector<double> ExpAvg(int64_t index) const;
    std::vector<double> MaxV(int64_t index) const;
    int64_t StepCount(int64_t index) const;
    int64_t NumParams() const;

private:
    struct ParamState
    {
        Tensor* values; // registered parameter tensor (owned by its layer)
        Tensor* grads;  // registered gradient tensor (owned by its layer)
        Tensor expAvg;  // exp_avg state
        Tensor maxV;    // max_v state
        int64_t step;
    };

    void Register(Tensor* valuesInit, Tensor* gradsInit);

    double lr;
    double beta1;
    double beta2;
    double eps;
    std::vector<ParamState> params;
};

} // namespace streamx

#endif // STREAMX_OPTIMIZER_H
