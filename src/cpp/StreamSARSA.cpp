//
// Stream-X: Stream-SARSA (implementation). See StreamSARSA.h for the
// reference semantics this mirrors. The fused lin2 path mirrors StreamQ.
//

#include "StreamSARSA.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace streamx
{

namespace
{
int64_t SarsaArgmaxOf(const std::vector<double>& values)
{
    int64_t best = 0;
    for (int64_t i = 1; i < static_cast<int64_t>(values.size()); i++)
    {
        if (values[static_cast<size_t>(i)] > values[static_cast<size_t>(best)])
        {
            best = i;
        }
    }
    return best;
}
} // namespace

StreamSARSA::StreamSARSA(int64_t nObsInit, int64_t nActionsInit, int64_t hiddenSizeInit,
                         double lrInit, double gammaInit, double lamdaInit, double betaInit,
                         double epsilonTargetInit, double epsilonStartInit, double explorationFractionInit,
                         int64_t totalStepsInit, double targetSparsityInit,
                         std::optional<uint64_t> seedInit)
    : nObs(nObsInit), nActions(nActionsInit), hiddenSize(hiddenSizeInit),
      gamma(gammaInit),
      epsilonTarget(epsilonTargetInit), epsilonStart(epsilonStartInit),
      epsilon(epsilonStartInit), explorationFraction(explorationFractionInit),
      totalSteps(totalStepsInit), timeStep(0),
      lin1(nObsInit, hiddenSizeInit),
      lin2(hiddenSizeInit, hiddenSizeInit),
      head(hiddenSizeInit, nActionsInit),
      ln1(), ln2(), act1(), act2(),
      optimizer(lrInit, gammaInit, lamdaInit, betaInit),
      rng(seedInit.has_value() ? *seedInit : std::random_device{}())
{
    if (this->nObs <= 0 || this->nActions <= 0 || this->hiddenSize <= 0)
    {
        throw std::invalid_argument("StreamSARSA: n_obs, n_actions and hidden_size must be positive");
    }
    if (this->totalSteps <= 0)
    {
        throw std::invalid_argument("StreamSARSA: total_steps must be positive");
    }
    if (this->explorationFraction < 0.0)
    {
        throw std::invalid_argument("StreamSARSA: exploration_fraction must be non-negative");
    }

    // sparse_init(self.modules(), target_sparsity=sparsity) in the reference.
    SparseInit({&this->lin1, &this->lin2, &this->head}, {}, targetSparsityInit, "uniform", seedInit);

    this->lin2.PackWeights();
    this->optimizer.AddLayer(&this->lin1);
    this->optimizer.AddLayer(&this->lin2);
    this->optimizer.AddLayer(&this->head);
    this->gradHead.Resize({this->nActions});
}

const Tensor& StreamSARSA::Forward(const Tensor& s)
{
    const Tensor& input = this->lin1.input;
    // Compare representations to distinguish signed zeros and NaN payloads.
    if (this->forwardValid && input.shape == s.shape && input.values.size() == s.values.size()
        && std::memcmp(input.values.data(), s.values.data(), s.values.size() * sizeof(double)) == 0)
    {
        return this->head.output;
    }
    this->forwardValid = false;
    this->lin1.Forward(s);
    this->ln1.Forward(this->lin1.output);
    this->act1.Forward(this->ln1.output);
    this->lin2.Forward(this->act1.output);
    this->ln2.Forward(this->lin2.output);
    this->act2.Forward(this->ln2.output);
    this->head.Forward(this->act2.output);
    this->forwardValid = true;
    return this->head.output;
}

Tensor StreamSARSA::Q(const Tensor& s)
{
    return this->Forward(s);
}

int64_t StreamSARSA::SampleAction(const Tensor& s)
{
    this->timeStep += 1;
    const double duration = this->explorationFraction * static_cast<double>(this->totalSteps);
    if (duration > 0.0)
    {
        const double slope = (this->epsilonTarget - this->epsilonStart) / duration;
        this->epsilon = std::max(slope * static_cast<double>(this->timeStep) + this->epsilonStart,
                                 this->epsilonTarget);
    }
    else
    {
        this->epsilon = this->epsilonTarget;
    }

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    if (uniform(this->rng) < this->epsilon)
    {
        // Pure random action; the reference computes no q-values here.
        std::uniform_int_distribution<int64_t> dist(0, this->nActions - 1);
        return dist(this->rng);
    }
    const Tensor& qValues = this->Forward(s);
    return SarsaArgmaxOf(qValues.values);
}

double StreamSARSA::UpdateParams(const Tensor& s, int64_t a, double r, const Tensor& sPrime, int64_t aPrime,
                                 bool terminated, bool truncated)
{
    if (a < 0 || a >= this->nActions)
    {
        throw std::invalid_argument("StreamSARSA::UpdateParams: action out of range");
    }
    if (aPrime < 0 || aPrime >= this->nActions)
    {
        throw std::invalid_argument("StreamSARSA::UpdateParams: a_prime out of range");
    }
    const bool reset = terminated || truncated;
    const double doneMask = terminated ? 0.0 : 1.0;

    if (s.shape.size() != 1 || s.shape[0] != this->nObs)
    {
        throw std::invalid_argument("StreamSARSA::UpdateParams: s must be 1-D of size n_obs");
    }
    // Run the successor first, then the predecessor last so its activations
    // are still live for backward.
    const Tensor& qSPrime = this->Forward(sPrime);
    const double qSPrimeAPrime = qSPrime.values[static_cast<size_t>(aPrime)];
    const double qSa = this->Forward(s).values[static_cast<size_t>(a)];
    const double tdTarget = r + this->gamma * qSPrimeAPrime * doneMask;
    const double delta = tdTarget - qSa;

    this->lin1.ZeroGrad();
    this->head.ZeroGrad();
    if (!this->lin2.packed)
    {
        this->lin2.ZeroGrad();
    }
    this->gradHead.values[static_cast<size_t>(a)] = 1.0;
    this->head.Backward(this->gradHead);
    this->gradHead.values[static_cast<size_t>(a)] = 0.0;
    this->act2.Backward(this->head.inputGrad);
    this->ln2.Backward(this->act2.inputGrad);
    const Linear* updatedLayer = nullptr;
#if defined(__AVX2__)
    if (this->lin2.packed)
    {
        // lin2's weights are the third optimizer parameter, after lin1's
        // weights and biases.
        this->optimizer.BackwardAndStepLinear(this->lin2, this->ln2.inputGrad, 2, delta, reset);
        updatedLayer = &this->lin2;
    }
    else
#endif
    {
        this->lin2.Backward(this->ln2.inputGrad);
    }
    this->act1.Backward(this->lin2.inputGrad);
    this->ln1.Backward(this->act1.inputGrad);
    this->lin1.Backward(this->ln1.inputGrad);
    this->forwardValid = false;
    this->optimizer.StepExcept(delta, reset, updatedLayer);
    return delta;
}

double StreamSARSA::Epsilon() const
{
    return this->epsilon;
}

int64_t StreamSARSA::TimeStep() const
{
    return this->timeStep;
}

int64_t StreamSARSA::NActions() const
{
    return this->nActions;
}

std::vector<double> StreamSARSA::FlatParams()
{
    std::vector<double> flat;
    for (const Linear* layer : {&this->lin1, &this->lin2, &this->head})
    {
        const auto weight = layer->Weight();
        flat.insert(flat.end(), weight.begin(), weight.end());
        flat.insert(flat.end(), layer->bias.values.begin(), layer->bias.values.end());
    }
    return flat;
}

void StreamSARSA::SetFlatParams(const std::vector<double>& valuesInit)
{
    this->forwardValid = false;
    size_t offset = 0;
    for (Linear* layer : {&this->lin1, &this->lin2, &this->head})
    {
        const size_t nWeights = layer->weight.values.size();
        if (offset + nWeights > valuesInit.size())
        {
            throw std::invalid_argument("SetFlatParams: values too small");
        }
        layer->SetWeight({valuesInit.begin() + static_cast<std::ptrdiff_t>(offset),
                          valuesInit.begin() + static_cast<std::ptrdiff_t>(offset + nWeights)});
        offset += nWeights;
        const size_t nBiases = layer->bias.values.size();
        if (offset + nBiases > valuesInit.size())
        {
            throw std::invalid_argument("SetFlatParams: values too small");
        }
        std::copy_n(valuesInit.begin() + static_cast<std::ptrdiff_t>(offset), nBiases,
                    layer->bias.values.begin());
        offset += nBiases;
    }
    if (offset != valuesInit.size())
    {
        throw std::invalid_argument("SetFlatParams: values too large");
    }
}

} // namespace streamx
