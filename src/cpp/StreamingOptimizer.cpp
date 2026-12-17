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
// Precision: float (float32) throughout; see StreamXLayers.cpp.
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
    StreamingOptimizer(float lrInit, float gammaInit, float lamdaInit, float betaInit, float epsInit = 1e-8f);

    // Register the weight and bias tensors of a layer, in that order, like
    // passing the layer's parameters to the torch optimizer.
    void AddLayer(Linear* layer);
    void AddLayer(Conv2d* layer);

    void ZeroGrad();                          // optimizer.zero_grad() equivalent
    void Step(float deltaInit = 1.0f, bool reset = false);

    // Driver/test helpers (mirror p.grad = ..., p, and optimizer.state[p]).
    void SetGrad(int64_t index, const std::vector<float>& valuesInit);
    std::vector<float> Param(int64_t index) const;
    std::vector<float> Trace(int64_t index) const;
    std::vector<float> MaxV(int64_t index) const;
    int64_t NumParams() const;

private:
    friend class StreamQ;
    friend class StreamSARSA;
    void BackwardAndStepLinear(Linear& layer, const Tensor& gradOutput, size_t paramIndex,
                               float delta, bool reset);
    void StepExcept(float delta, bool reset, const Linear* updatedLayer);

    struct ParamState
    {
        Tensor* values; // registered parameter tensor (owned by its layer)
        Tensor* grads;  // registered gradient tensor (owned by its layer)
        Tensor trace;   // eligibility_trace state
        Tensor maxV;    // max_v state
    };

    void Register(Tensor* valuesInit, Tensor* gradsInit);

    float lr;
    float gamma;
    float lamda;
    float beta;
    float eps;
    std::vector<ParamState> params;
};

class BoundedOptimizer
{
public:
    BoundedOptimizer(float lrInit, float beta1Init, float beta2Init, float epsInit = 1e-8f);

    void AddLayer(Linear* layer);
    void AddLayer(Conv2d* layer);

    void ZeroGrad();
    void Step();

    // Driver/test helpers.
    void SetGrad(int64_t index, const std::vector<float>& valuesInit);
    std::vector<float> Param(int64_t index) const;
    std::vector<float> ExpAvg(int64_t index) const;
    std::vector<float> MaxV(int64_t index) const;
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

    float lr;
    float beta1;
    float beta2;
    float eps;
    std::vector<ParamState> params;
};

// ---------------------------------------------------- StreamingOptimizer --

StreamingOptimizer::StreamingOptimizer(float lrInit, float gammaInit, float lamdaInit, float betaInit,
                                        float epsInit)
    : lr(lrInit), gamma(gammaInit), lamda(lamdaInit), beta(betaInit), eps(epsInit)
{
    if (!(this->lr >= 0.0f))
    {
        throw std::invalid_argument("lr must be non-negative");
    }
    if (!(this->beta >= 0.0f && this->beta < 1.0f))
    {
        throw std::invalid_argument("beta must be the retained fraction in [0, 1)");
    }
    if (!(this->eps > 0.0f))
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

void StreamingOptimizer::Step(float deltaInit, bool reset)
{
    this->StepExcept(deltaInit, reset, nullptr);
}

void StreamingOptimizer::StepExcept(float deltaInit, bool reset, const Linear* updatedLayer)
{
    const float traceDecay = this->gamma * this->lamda;
    const float stepSize = this->lr * deltaInit;
    const float absDelta = std::abs(deltaInit);
    const Tensor* updatedWeights = updatedLayer ? &updatedLayer->weight : nullptr;
    for (ParamState& p : this->params)
    {
        if (p.values == updatedWeights)
        {
            continue;
        }
        const int64_t n = p.values->Numel();
        float* values = p.values->values.data();
        const float* grad = p.grads->values.data();
        float* e = p.trace.values.data();
        float* maxV = p.maxV.values.data();
        for (int64_t i = 0; i < n; i++)
        {
            e[i] = e[i] * traceDecay + grad[i];
            const float candidate = std::abs(e[i]) * absDelta;
            const float grown = maxV[i] * this->beta;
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
                                                float delta, bool reset)
{
    if (layer.inputGrad.shape.empty())
    {
        layer.inputGrad.Resize({layer.inFeatures});
    }
    else
    {
        layer.inputGrad.Zero();
    }
    float* inputGradient = layer.inputGrad.values.data();
    const float* x = layer.input.values.data();
    float* weights = layer.weight.values.data();
    float* trace = this->params[paramIndex].trace.values.data();
    float* maxV = this->params[paramIndex].maxV.values.data();
    constexpr int64_t packedRows = Linear::packedRows;
    const __m256 decay = _mm256_set1_ps(this->gamma * this->lamda);
    const __m256 stepSize = _mm256_set1_ps(this->lr * delta);
    const __m256 absDelta = _mm256_set1_ps(std::abs(delta));
    const __m256 beta = _mm256_set1_ps(this->beta);
    const __m256 eps = _mm256_set1_ps(this->eps);
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 zero = _mm256_setzero_ps();

    for (int64_t row = 0; row < layer.outFeatures; row += packedRows)
    {
        for (int64_t column = 0; column < layer.inFeatures; column += 8)
        {
            __m256 dx = _mm256_loadu_ps(inputGradient + column);
            for (int64_t lane = 0; lane < packedRows; lane += 8)
            {
                const __m256 dy = _mm256_loadu_ps(gradOutput.values.data() + row + lane);
                const int64_t offset = column * packedRows + lane;
                __m256 products[8];
                for (int64_t i = 0; i < 8; ++i)
                {
                    products[i] = _mm256_mul_ps(_mm256_loadu_ps(weights + offset + i * packedRows), dy);
                }

                // Transpose the tile so the input gradient can add its
                // contributions in the original output-row order.
                __m256 rows[8];
                for (int64_t i = 0; i < 8; i += 4)
                {
                    const __m256 lo01 = _mm256_unpacklo_ps(products[i], products[i + 1]);
                    const __m256 hi01 = _mm256_unpackhi_ps(products[i], products[i + 1]);
                    const __m256 lo23 = _mm256_unpacklo_ps(products[i + 2], products[i + 3]);
                    const __m256 hi23 = _mm256_unpackhi_ps(products[i + 2], products[i + 3]);
                    rows[i] = _mm256_shuffle_ps(lo01, lo23, 0x44);
                    rows[i + 1] = _mm256_shuffle_ps(lo01, lo23, 0xEE);
                    rows[i + 2] = _mm256_shuffle_ps(hi01, hi23, 0x44);
                    rows[i + 3] = _mm256_shuffle_ps(hi01, hi23, 0xEE);
                }
                for (int64_t i = 0; i < 4; ++i)
                {
                    dx = _mm256_add_ps(dx, _mm256_permute2f128_ps(rows[i], rows[i + 4], 0x20));
                }
                for (int64_t i = 0; i < 4; ++i)
                {
                    dx = _mm256_add_ps(dx, _mm256_permute2f128_ps(rows[i], rows[i + 4], 0x31));
                }

                // The old weights have contributed to dx and can now be
                // updated. These gradient accumulators start at +0 per step.
                for (int64_t i = 0; i < 8; ++i)
                {
                    const int64_t index = offset + i * packedRows;
                    const __m256 grad = _mm256_add_ps(zero, _mm256_mul_ps(dy, _mm256_set1_ps(x[column + i])));
                    const __m256 e = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(trace + index), decay), grad);
                    const __m256 candidate = _mm256_mul_ps(_mm256_and_ps(e, absMask), absDelta);
                    const __m256 grown = _mm256_mul_ps(_mm256_loadu_ps(maxV + index), beta);
                    // maxps returns its second operand on a tie or unordered compare.
                    const __m256 max = _mm256_max_ps(grown, candidate);
                    const __m256 update = _mm256_div_ps(_mm256_mul_ps(stepSize, e), _mm256_add_ps(max, eps));
                    _mm256_storeu_ps(weights + index, _mm256_add_ps(_mm256_loadu_ps(weights + index), update));
                    _mm256_storeu_ps(trace + index, reset ? zero : e);
                    _mm256_storeu_ps(maxV + index, max);
                }
            }
            _mm256_storeu_ps(inputGradient + column, dx);
        }
        weights += layer.inFeatures * packedRows;
        trace += layer.inFeatures * packedRows;
        maxV += layer.inFeatures * packedRows;
    }
    // Bias state is handled by the usual optimizer pass.
    for (int64_t row = 0; row < layer.outFeatures; ++row)
    {
        layer.biasGrad.values[static_cast<size_t>(row)] = 0.0f + gradOutput.values[static_cast<size_t>(row)];
    }
}

#endif

void StreamingOptimizer::SetGrad(int64_t index, const std::vector<float>& valuesInit)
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

std::vector<float> StreamingOptimizer::Param(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("Param: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].values->values;
}

std::vector<float> StreamingOptimizer::Trace(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("Trace: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].trace.values;
}

std::vector<float> StreamingOptimizer::MaxV(int64_t index) const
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

BoundedOptimizer::BoundedOptimizer(float lrInit, float beta1Init, float beta2Init, float epsInit)
    : lr(lrInit), beta1(beta1Init), beta2(beta2Init), eps(epsInit)
{
    if (!(this->lr >= 0.0f))
    {
        throw std::invalid_argument("lr must be non-negative");
    }
    if (!(this->beta1 >= 0.0f && this->beta1 < 1.0f) || !(this->beta2 >= 0.0f && this->beta2 < 1.0f))
    {
        throw std::invalid_argument("betas must contain two values in [0, 1)");
    }
    if (!(this->eps > 0.0f))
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
        float* values = p.values->values.data();
        const float* grad = p.grads->values.data();
        float* expAvg = p.expAvg.values.data();
        float* maxV = p.maxV.values.data();

        // exp_avg = beta1 * exp_avg + (1 - beta1) * grad
        for (int64_t i = 0; i < n; i++)
        {
            expAvg[i] = this->beta1 * expAvg[i] + (1.0f - this->beta1) * grad[i];
        }
        // corrected = exp_avg / (1 - beta1^step); max_v = max(beta2*max_v, |corrected|)
        const float biasCorrection = 1.0f - std::pow(this->beta1, static_cast<float>(p.step));
        for (int64_t i = 0; i < n; i++)
        {
            const float corrected = expAvg[i] / biasCorrection;
            const float candidate = std::abs(corrected);
            const float grown = maxV[i] * this->beta2;
            maxV[i] = grown > candidate ? grown : candidate;
            values[i] += -this->lr * corrected / (maxV[i] + this->eps);
        }
    }
}

void BoundedOptimizer::SetGrad(int64_t index, const std::vector<float>& valuesInit)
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

std::vector<float> BoundedOptimizer::Param(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("Param: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].values->values;
}

std::vector<float> BoundedOptimizer::ExpAvg(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::out_of_range("ExpAvg: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].expAvg.values;
}

std::vector<float> BoundedOptimizer::MaxV(int64_t index) const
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
