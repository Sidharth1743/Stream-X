//
// Stream-X: Stream-Q (implementation). See StreamQ.h for the reference
// semantics this mirrors.
//

#include "StreamQ.h"
#include <algorithm>
#include <stdexcept>

namespace streamx
{

namespace
{
int64_t ArgmaxOf(const std::vector<double>& values)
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

StreamQ::StreamQ(int64_t nObsInit, int64_t nActionsInit, int64_t hiddenSizeInit,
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
    if (this->nObs <= 0 || this->nActions <= 1 || this->hiddenSize <= 0)
    {
        throw std::invalid_argument("StreamQ: n_obs, hidden_size must be positive and n_actions > 1");
    }
    if (this->totalSteps <= 0)
    {
        throw std::invalid_argument("StreamQ: total_steps must be positive");
    }
    if (this->explorationFraction < 0.0)
    {
        throw std::invalid_argument("StreamQ: exploration_fraction must be non-negative");
    }

    // sparse_init(self.modules(), target_sparsity=sparsity) in the reference.
    SparseInit({&this->lin1, &this->lin2, &this->head}, {}, targetSparsityInit, "uniform", seedInit);

    this->optimizer.AddLayer(&this->lin1);
    this->optimizer.AddLayer(&this->lin2);
    this->optimizer.AddLayer(&this->head);
}

void StreamQ::Forward(const Tensor& s)
{
    this->lin1.Forward(s);
    this->ln1.Forward(this->lin1.Output());
    this->act1.Forward(this->ln1.Output());
    this->lin2.Forward(this->act1.Output());
    this->ln2.Forward(this->lin2.Output());
    this->act2.Forward(this->ln2.Output());
    this->head.Forward(this->act2.Output());
}

Tensor StreamQ::Q(const Tensor& s)
{
    this->Forward(s);
    return this->head.Output();
}

std::pair<int64_t, bool> StreamQ::SampleAction(const Tensor& s)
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

    const Tensor qValues = this->Q(s);
    const int64_t greedyAction = ArgmaxOf(qValues.values);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    if (uniform(this->rng) < this->epsilon)
    {
        std::uniform_int_distribution<int64_t> dist(0, this->nActions - 1);
        const int64_t randomAction = dist(this->rng);
        if (greedyAction == randomAction)
        {
            return {randomAction, false};
        }
        return {randomAction, true};
    }
    return {greedyAction, false};
}

double StreamQ::UpdateParams(const Tensor& s, int64_t a, double r, const Tensor& sPrime,
                             bool terminated, bool truncated, bool isNongreedy)
{
    if (a < 0 || a >= this->nActions)
    {
        throw std::invalid_argument("StreamQ::UpdateParams: action out of range");
    }
    const bool reset = terminated || truncated || isNongreedy;
    const double doneMask = terminated ? 0.0 : 1.0;

    this->Forward(s);
    const Tensor qS = this->head.Output();
    this->Forward(sPrime);
    const Tensor qSPrime = this->head.Output();

    double maxQSPrime = qSPrime.values[0];
    for (int64_t i = 1; i < this->nActions; i++)
    {
        maxQSPrime = std::max(maxQSPrime, qSPrime.values[static_cast<size_t>(i)]);
    }
    const double qSa = qS.values[static_cast<size_t>(a)];
    const double tdTarget = r + this->gamma * maxQSPrime * doneMask;
    const double delta = tdTarget - qSa;

    // The layers cache a single forward pass, and sPrime's forward above
    // overwrote s's activations - rebuild s's pass so the backward chain
    // (below) flows through the s graph, exactly like autograd does.
    this->Forward(s);
    this->optimizer.ZeroGrad();
    Tensor gradHead({this->nActions});
    gradHead.values[static_cast<size_t>(a)] = 1.0;
    this->head.Backward(gradHead);
    this->act2.Backward(this->head.InputGrad());
    this->ln2.Backward(this->act2.InputGrad());
    this->lin2.Backward(this->ln2.InputGrad());
    this->act1.Backward(this->lin2.InputGrad());
    this->ln1.Backward(this->act1.InputGrad());
    this->lin1.Backward(this->ln1.InputGrad());
    this->optimizer.Step(delta, reset);
    return delta;
}

double StreamQ::Epsilon() const
{
    return this->epsilon;
}

int64_t StreamQ::TimeStep() const
{
    return this->timeStep;
}

int64_t StreamQ::NActions() const
{
    return this->nActions;
}

std::vector<double> StreamQ::FlatParams()
{
    std::vector<double> flat;
    flat.reserve(4 * 1024);
    for (const Tensor* t : {this->lin1.WeightTensor(), this->lin1.BiasTensor(),
                            this->lin2.WeightTensor(), this->lin2.BiasTensor(),
                            this->head.WeightTensor(), this->head.BiasTensor()})
    {
        flat.insert(flat.end(), t->values.begin(), t->values.end());
    }
    return flat;
}

void StreamQ::SetFlatParams(const std::vector<double>& valuesInit)
{
    size_t offset = 0;
    for (Tensor* t : {this->lin1.WeightTensor(), this->lin1.BiasTensor(),
                      this->lin2.WeightTensor(), this->lin2.BiasTensor(),
                      this->head.WeightTensor(), this->head.BiasTensor()})
    {
        const size_t n = static_cast<size_t>(t->Numel());
        if (offset + n > valuesInit.size())
        {
            throw std::invalid_argument("SetFlatParams: values too small");
        }
        std::copy(valuesInit.begin() + static_cast<std::ptrdiff_t>(offset),
                  valuesInit.begin() + static_cast<std::ptrdiff_t>(offset + n),
                  t->values.begin());
        offset += n;
    }
    if (offset != valuesInit.size())
    {
        throw std::invalid_argument("SetFlatParams: values too large");
    }
}

} // namespace streamx
