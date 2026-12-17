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
// Precision: double (float64) throughout; see StreamXLayers.cpp.
//

#include <cstdint>
#include <vector>
#include <cmath>
#include <stdexcept>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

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

// ---------------------------------------------------- StreamingOptimizer --

StreamingOptimizer::StreamingOptimizer(double lrInit, double gammaInit, double lamdaInit, double betaInit,
                                        double epsInit)
    : lr(lrInit), gamma(gammaInit), lamda(lamdaInit), beta(betaInit), eps(epsInit)
{
    if (!(this->lr >= 0.0))
    {
        throw std::invalid_argument("lr must be non-negative");
    }
    if (!(this->beta >= 0.0 && this->beta < 1.0))
    {
        throw std::invalid_argument("beta must be the retained fraction in [0, 1)");
    }
    if (!(this->eps > 0.0))
    {
        throw std::invalid_argument("eps must be positive");
    }
}

void StreamingOptimizer::Register(Tensor* valuesInit, Tensor* gradsInit)
{
    ParamState state;
    state.values = valuesInit;
    state.grads = gradsInit;
    state.trace.Resize(valuesInit->shape); // zeros, like torch.zeros_like
    state.maxV.Resize(valuesInit->shape);
    this->params.push_back(std::move(state));
}

void StreamingOptimizer::AddLayer(Linear* layer)
{
    this->Register(layer->WeightTensor(), layer->WeightGradTensor());
    this->Register(layer->BiasTensor(), layer->BiasGradTensor());
}

void StreamingOptimizer::AddLayer(Conv2d* layer)
{
    this->Register(layer->WeightTensor(), layer->WeightGradTensor());
    this->Register(layer->BiasTensor(), layer->BiasGradTensor());
}

void StreamingOptimizer::ZeroGrad()
{
    for (ParamState& p : this->params)
    {
        p.grads->Zero();
    }
}

void StreamingOptimizer::Step(double deltaInit, bool reset)
{
    this->StepExcept(deltaInit, reset, nullptr);
}

void StreamingOptimizer::StepExcept(double deltaInit, bool reset, const Linear* updatedLayer)
{
    const double traceDecay = this->gamma * this->lamda;
    const double stepSize = this->lr * deltaInit;
    const double absDelta = std::abs(deltaInit);
    const Tensor* updatedWeights = updatedLayer ? &updatedLayer->weight : nullptr;
    for (ParamState& p : this->params)
    {
        if (p.values == updatedWeights)
        {
            continue;
        }
        const int64_t n = p.values->Numel();
        double* values = p.values->values.data();
        const double* grad = p.grads->values.data();
        double* e = p.trace.values.data();
        double* maxV = p.maxV.values.data();
        for (int64_t i = 0; i < n; i++)
        {
            e[i] = e[i] * traceDecay + grad[i];
            const double candidate = std::abs(e[i]) * absDelta;
            const double grown = maxV[i] * this->beta;
            maxV[i] = grown > candidate ? grown : candidate;
            values[i] += stepSize * e[i] / (maxV[i] + this->eps);
        }
        if (reset)
        {
            p.trace.Zero(); // zeroed after the update, exactly like the reference
        }
    }
}

#if defined(__AVX2__)
void StreamingOptimizer::BackwardAndStepLinear(Linear& layer, const Tensor& gradOutput, size_t paramIndex,
                                                double delta, bool reset)
{
    if (layer.inputGrad.shape.empty())
    {
        layer.inputGrad.Resize({layer.inFeatures});
    }
    else
    {
        layer.inputGrad.Zero();
    }
    double* inputGradient = layer.inputGrad.values.data();
    const double* x = layer.input.values.data();
    double* weights = layer.weight.values.data();
    double* trace = this->params[paramIndex].trace.values.data();
    double* maxV = this->params[paramIndex].maxV.values.data();
    constexpr int64_t packedRows = Linear::packedRows;
    const __m256d decay = _mm256_set1_pd(this->gamma * this->lamda);
    const __m256d stepSize = _mm256_set1_pd(this->lr * delta);
    const __m256d absDelta = _mm256_set1_pd(std::abs(delta));
    const __m256d beta = _mm256_set1_pd(this->beta);
    const __m256d eps = _mm256_set1_pd(this->eps);
    const __m256d absMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    const __m256d zero = _mm256_setzero_pd();

    for (int64_t row = 0; row < layer.outFeatures; row += packedRows)
    {
        for (int64_t column = 0; column < layer.inFeatures; column += 4)
        {
            __m256d dx = _mm256_loadu_pd(inputGradient + column);
            for (int64_t lane = 0; lane < packedRows; lane += 4)
            {
                const __m256d dy = _mm256_loadu_pd(gradOutput.values.data() + row + lane);
                const int64_t offset = column * packedRows + lane;
                double* w = weights + offset;
                const __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(w), dy);
                const __m256d p1 = _mm256_mul_pd(_mm256_loadu_pd(w + packedRows), dy);
                const __m256d p2 = _mm256_mul_pd(_mm256_loadu_pd(w + 2 * packedRows), dy);
                const __m256d p3 = _mm256_mul_pd(_mm256_loadu_pd(w + 3 * packedRows), dy);

                // Transpose four contributions so a vector contains adjacent
                // input gradients. Accumulate in the original output-row order.
                const __m256d lo01 = _mm256_unpacklo_pd(p0, p1);
                const __m256d hi01 = _mm256_unpackhi_pd(p0, p1);
                const __m256d lo23 = _mm256_unpacklo_pd(p2, p3);
                const __m256d hi23 = _mm256_unpackhi_pd(p2, p3);
                dx = _mm256_add_pd(dx, _mm256_permute2f128_pd(lo01, lo23, 0x20));
                dx = _mm256_add_pd(dx, _mm256_permute2f128_pd(hi01, hi23, 0x20));
                dx = _mm256_add_pd(dx, _mm256_permute2f128_pd(lo01, lo23, 0x31));
                dx = _mm256_add_pd(dx, _mm256_permute2f128_pd(hi01, hi23, 0x31));

                // The old weights have contributed to dx and can now be
                // updated. These gradient accumulators start at +0 per step.
                for (int64_t i = 0; i < 4; ++i)
                {
                    const int64_t index = offset + i * packedRows;
                    const __m256d grad = _mm256_add_pd(zero, _mm256_mul_pd(dy, _mm256_set1_pd(x[column + i])));
                    const __m256d e = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(trace + index), decay), grad);
                    const __m256d candidate = _mm256_mul_pd(_mm256_and_pd(e, absMask), absDelta);
                    const __m256d grown = _mm256_mul_pd(_mm256_loadu_pd(maxV + index), beta);
                    // maxpd returns its second operand on a tie or unordered compare.
                    const __m256d max = _mm256_max_pd(grown, candidate);
                    const __m256d update = _mm256_div_pd(_mm256_mul_pd(stepSize, e), _mm256_add_pd(max, eps));
                    _mm256_storeu_pd(weights + index, _mm256_add_pd(_mm256_loadu_pd(weights + index), update));
                    _mm256_storeu_pd(trace + index, reset ? zero : e);
                    _mm256_storeu_pd(maxV + index, max);
                }
            }
            _mm256_storeu_pd(inputGradient + column, dx);
        }
        weights += layer.inFeatures * packedRows;
        trace += layer.inFeatures * packedRows;
        maxV += layer.inFeatures * packedRows;
    }
    // Bias state is handled by the usual optimizer pass.
    for (int64_t row = 0; row < layer.outFeatures; ++row)
    {
        layer.biasGrad.values[static_cast<size_t>(row)] = 0.0 + gradOutput.values[static_cast<size_t>(row)];
    }
}

#endif

void StreamingOptimizer::SetGrad(int64_t index, const std::vector<double>& valuesInit)
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("SetGrad: parameter index out of range");
    }
    Tensor* grads = this->params[static_cast<size_t>(index)].grads;
    if (static_cast<int64_t>(valuesInit.size()) != grads->Numel())
    {
        throw std::invalid_argument("SetGrad: values size does not match parameter");
    }
    grads->values = valuesInit;
}

std::vector<double> StreamingOptimizer::Param(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("Param: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].values->values;
}

std::vector<double> StreamingOptimizer::Trace(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("Trace: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].trace.values;
}

std::vector<double> StreamingOptimizer::MaxV(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("MaxV: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].maxV.values;
}

int64_t StreamingOptimizer::NumParams() const
{
    return static_cast<int64_t>(this->params.size());
}

// ------------------------------------------------------- BoundedOptimizer --

BoundedOptimizer::BoundedOptimizer(double lrInit, double beta1Init, double beta2Init, double epsInit)
    : lr(lrInit), beta1(beta1Init), beta2(beta2Init), eps(epsInit)
{
    if (!(this->lr >= 0.0))
    {
        throw std::invalid_argument("lr must be non-negative");
    }
    if (!(this->beta1 >= 0.0 && this->beta1 < 1.0) || !(this->beta2 >= 0.0 && this->beta2 < 1.0))
    {
        throw std::invalid_argument("betas must contain two values in [0, 1)");
    }
    if (!(this->eps > 0.0))
    {
        throw std::invalid_argument("eps must be positive");
    }
}

void BoundedOptimizer::Register(Tensor* valuesInit, Tensor* gradsInit)
{
    ParamState state;
    state.values = valuesInit;
    state.grads = gradsInit;
    state.expAvg.Resize(valuesInit->shape);
    state.maxV.Resize(valuesInit->shape);
    state.step = 0;
    this->params.push_back(std::move(state));
}

void BoundedOptimizer::AddLayer(Linear* layer)
{
    this->Register(layer->WeightTensor(), layer->WeightGradTensor());
    this->Register(layer->BiasTensor(), layer->BiasGradTensor());
}

void BoundedOptimizer::AddLayer(Conv2d* layer)
{
    this->Register(layer->WeightTensor(), layer->WeightGradTensor());
    this->Register(layer->BiasTensor(), layer->BiasGradTensor());
}

void BoundedOptimizer::ZeroGrad()
{
    for (ParamState& p : this->params)
    {
        p.grads->Zero();
    }
}

void BoundedOptimizer::Step()
{
    for (ParamState& p : this->params)
    {
        p.step += 1;
        const int64_t n = p.values->Numel();
        double* values = p.values->values.data();
        const double* grad = p.grads->values.data();
        double* expAvg = p.expAvg.values.data();
        double* maxV = p.maxV.values.data();

        // exp_avg = beta1 * exp_avg + (1 - beta1) * grad
        for (int64_t i = 0; i < n; i++)
        {
            expAvg[i] = this->beta1 * expAvg[i] + (1.0 - this->beta1) * grad[i];
        }
        // corrected = exp_avg / (1 - beta1^step); max_v = max(beta2*max_v, |corrected|)
        const double biasCorrection = 1.0 - std::pow(this->beta1, static_cast<double>(p.step));
        for (int64_t i = 0; i < n; i++)
        {
            const double corrected = expAvg[i] / biasCorrection;
            const double candidate = std::abs(corrected);
            const double grown = maxV[i] * this->beta2;
            maxV[i] = grown > candidate ? grown : candidate;
            values[i] += -this->lr * corrected / (maxV[i] + this->eps);
        }
    }
}

void BoundedOptimizer::SetGrad(int64_t index, const std::vector<double>& valuesInit)
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("SetGrad: parameter index out of range");
    }
    Tensor* grads = this->params[static_cast<size_t>(index)].grads;
    if (static_cast<int64_t>(valuesInit.size()) != grads->Numel())
    {
        throw std::invalid_argument("SetGrad: values size does not match parameter");
    }
    grads->values = valuesInit;
}

std::vector<double> BoundedOptimizer::Param(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("Param: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].values->values;
}

std::vector<double> BoundedOptimizer::ExpAvg(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("ExpAvg: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].expAvg.values;
}

std::vector<double> BoundedOptimizer::MaxV(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("MaxV: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].maxV.values;
}

int64_t BoundedOptimizer::StepCount(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("StepCount: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].step;
}

int64_t BoundedOptimizer::NumParams() const
{
    return static_cast<int64_t>(this->params.size());
}

} // namespace streamx
