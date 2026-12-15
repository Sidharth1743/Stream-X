//
// Stream-X: streaming optimizers (implementation). See StreamingOptimizer.h
// for the exact reference math this implements.
//

#include "StreamingOptimizer.h"
#include <cmath>
#include <stdexcept>

namespace streamx
{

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
    const double traceDecay = this->gamma * this->lamda;
    const double stepSize = this->lr * deltaInit;
    const double absDelta = std::abs(deltaInit);
    for (ParamState& p : this->params)
    {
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
