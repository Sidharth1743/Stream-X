//
// Stream-X: observation and reward transforms, converted from
// obs_reward_transforms.py.
//
// SampleMeanStd: Welford-style running mean and SAMPLE variance per element.
//   first update (count == 0): mean <- x, p <- 0, then the moment update
//   every update:             new_count  = count + 1
//                             new_mean   = mean + (x - mean) / new_count
//                             p          = p + (x - mean) * (x - new_mean)
//                             var        = 1 if new_count < 2 else p / (new_count - 1)
// (p is the M2 moment; var is the unbiased sample variance. The reference
// seeds p with ones, but the count==0 branch always rewrites it to zeros
// before any use - mirrored here for faithfulness.)
//
// NormalizeObservation: running per-element observation normalization.
//   shared_axis = -1: one stat per observation element.
//   shared_axis = a : one stat per FRAME; the a-th axis is the stack axis
//   (Atari FrameStack(4) on (4,84,84) with a=0 -> stats over (84,84)), each
//   frame in the stack updates the same stats sequentially, and mean/var are
//   broadcast back over the stack axis.
//   normalize(x) updates the stats FIRST, then returns
//   (x - mean) / sqrt(var + epsilon), eps default 1e-8 (torch default eps is
//   NOT used here; the reference passes gym's default).
//   The optional `transform` of the reference is driver-side in C++: apply it
//   to the observation before calling Normalize.
//
// ScaleReward: discounted-return-trace reward scaling.
//   trace = gamma * trace + reward            (BEFORE the stats update)
//   stats.update(trace)
//   scaled = reward / sqrt(var + epsilon)     (RAW reward, not the trace)
//   if terminated or truncated: trace = 0     (AFTER scaling; stats persist)
//
// Precision decision: the core runs in double (float64) project-wide; the
// reference runs these transforms in float32 numpy. Formulas are identical;
// see StreamXLayers.cpp.
//

#include <cstdint>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace streamx
{

class SampleMeanStd
{
public:
    explicit SampleMeanStd(const std::vector<int64_t>& shapeInit = {});

    void Update(const Tensor& x);
    Tensor Mean() const;
    Tensor Var() const;
    int64_t Count() const;

private:
    Tensor mean; // zeros
    Tensor var;  // ones
    Tensor p;    // M2 moment; reference seeds ones, rewritten to zeros on the first update
    int64_t count;
};

class NormalizeObservation
{
public:
    // sharedAxis: -1 = none; otherwise the stack axis excluded from the stats.
    NormalizeObservation(const std::vector<int64_t>& obsShapeInit, double epsilonInit = 1e-8,
                         int64_t sharedAxisInit = -1);

    Tensor Normalize(const Tensor& obs);

    Tensor Mean() const;
    Tensor Var() const;
    int64_t Count() const;
    double Epsilon() const;

private:
    std::vector<int64_t> obsShape;
    int64_t sharedAxis;
    double epsilon;
    SampleMeanStd stats;
};

class ScaleReward
{
public:
    explicit ScaleReward(double gammaInit = 0.99, double epsilonInit = 1e-8);

    double Scale(double reward, bool terminated = false, bool truncated = false);

    double RewardTrace() const;
    double Var() const;
    double Mean() const;
    int64_t Count() const;

private:
    SampleMeanStd stats; // scalar stats, shape {}
    double rewardTrace;
    double gamma;
    double epsilon;
};

namespace
{
std::vector<int64_t> UnravelIndex(int64_t flat, const std::vector<int64_t>& shape)
{
    std::vector<int64_t> multi(shape.size());
    int64_t rem = flat;
    for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; d--)
    {
        multi[static_cast<size_t>(d)] = rem % shape[static_cast<size_t>(d)];
        rem /= shape[static_cast<size_t>(d)];
    }
    return multi;
}

int64_t RavelIndex(const std::vector<int64_t>& multi, const std::vector<int64_t>& shape)
{
    int64_t flat = 0;
    int64_t stride = 1;
    for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; d--)
    {
        flat += multi[static_cast<size_t>(d)] * stride;
        stride *= shape[static_cast<size_t>(d)];
    }
    return flat;
}
} // namespace

// ------------------------------------------------------------ SampleMeanStd --

SampleMeanStd::SampleMeanStd(const std::vector<int64_t>& shapeInit)
    : mean(shapeInit), var(shapeInit), p(shapeInit), count(0)
{
    // Reference seeds: mean zeros, var ones, p ones (p is rewritten to zeros
    // by the count==0 branch of the first Update before any use).
    this->var.values.assign(this->var.values.size(), 1.0);
    this->p.values.assign(this->p.values.size(), 1.0);
}

void SampleMeanStd::Update(const Tensor& x)
{
    if (x.shape != this->mean.shape)
    {
        throw std::invalid_argument("SampleMeanStd::Update: input shape does not match stats shape");
    }
    if (this->count == 0)
    {
        this->mean.values = x.values;
        this->p.Zero(); // zeros_like(x) in the reference
    }
    const int64_t newCount = this->count + 1;
    const int64_t n = this->mean.Numel();
    for (int64_t i = 0; i < n; i++)
    {
        const double meanOld = this->mean.values[static_cast<size_t>(i)];
        const double xi = x.values[static_cast<size_t>(i)];
        const double newMean = meanOld + (xi - meanOld) / static_cast<double>(newCount);
        const double pNew = this->p.values[static_cast<size_t>(i)] + (xi - meanOld) * (xi - newMean);
        const double newVar = newCount < 2 ? 1.0 : pNew / static_cast<double>(newCount - 1);
        this->mean.values[static_cast<size_t>(i)] = newMean;
        this->p.values[static_cast<size_t>(i)] = pNew;
        this->var.values[static_cast<size_t>(i)] = newVar;
    }
    this->count = newCount;
}

Tensor SampleMeanStd::Mean() const
{
    return this->mean;
}

Tensor SampleMeanStd::Var() const
{
    return this->var;
}

int64_t SampleMeanStd::Count() const
{
    return this->count;
}

// ------------------------------------------------------ NormalizeObservation --

NormalizeObservation::NormalizeObservation(const std::vector<int64_t>& obsShapeInit, double epsilonInit,
                                           int64_t sharedAxisInit)
    : obsShape(obsShapeInit), sharedAxis(sharedAxisInit), epsilon(epsilonInit),
      stats(sharedAxisInit < 0 ? obsShapeInit
                               : [&]
      {
          std::vector<int64_t> statsShape;
          for (int64_t d = 0; d < static_cast<int64_t>(obsShapeInit.size()); d++)
          {
              if (d != sharedAxisInit)
              {
                  statsShape.push_back(obsShapeInit[static_cast<size_t>(d)]);
              }
          }
          if (statsShape.empty())
          {
              throw std::invalid_argument("NormalizeObservation: shared_axis cannot exclude every axis");
          }
          return statsShape;
      }())
{
    if (this->epsilon < 0.0)
    {
        throw std::invalid_argument("NormalizeObservation: epsilon must be non-negative");
    }
    if (this->sharedAxis >= static_cast<int64_t>(this->obsShape.size()))
    {
        throw std::invalid_argument("NormalizeObservation: shared_axis out of range");
    }
}

Tensor NormalizeObservation::Normalize(const Tensor& obs)
{
    if (obs.shape != this->obsShape)
    {
        throw std::invalid_argument("NormalizeObservation::Normalize: observation shape mismatch");
    }
    Tensor out(this->obsShape);

    if (this->sharedAxis < 0)
    {
        // One stat per observation element.
        this->stats.Update(obs);
        const std::vector<double>& mean = this->stats.Mean().values;
        const std::vector<double>& var = this->stats.Var().values;
        for (int64_t i = 0; i < out.Numel(); i++)
        {
            out.values[static_cast<size_t>(i)] =
                (obs.values[static_cast<size_t>(i)] - mean[static_cast<size_t>(i)])
                / std::sqrt(var[static_cast<size_t>(i)] + this->epsilon);
        }
        return out;
    }

    // Per-frame stats: each frame in the stack updates the same stats
    // sequentially (np.moveaxis(obs, shared_axis, 0) order), then mean/var
    // are broadcast back over the stack axis.
    const int64_t numFrames = this->obsShape[static_cast<size_t>(this->sharedAxis)];
    const std::vector<int64_t> statsShape = this->stats.Mean().shape;
    for (int64_t f = 0; f < numFrames; f++)
    {
        Tensor frame(statsShape);
        for (int64_t si = 0; si < frame.Numel(); si++)
        {
            const std::vector<int64_t> statsMulti = UnravelIndex(si, statsShape);
            std::vector<int64_t> obsMulti;
            obsMulti.reserve(this->obsShape.size());
            for (int64_t d = 0; d < static_cast<int64_t>(this->obsShape.size()); d++)
            {
                if (d == this->sharedAxis)
                {
                    obsMulti.push_back(f);
                }
                else
                {
                    obsMulti.push_back(statsMulti[static_cast<size_t>(d < this->sharedAxis ? d : d - 1)]);
                }
            }
            frame.values[static_cast<size_t>(si)] = obs.values[static_cast<size_t>(RavelIndex(obsMulti, this->obsShape))];
        }
        this->stats.Update(frame);
    }

    const std::vector<double>& mean = this->stats.Mean().values;
    const std::vector<double>& var = this->stats.Var().values;
    for (int64_t oi = 0; oi < out.Numel(); oi++)
    {
        const std::vector<int64_t> obsMulti = UnravelIndex(oi, this->obsShape);
        std::vector<int64_t> statsMulti;
        statsMulti.reserve(statsShape.size());
        for (int64_t d = 0; d < static_cast<int64_t>(this->obsShape.size()); d++)
        {
            if (d != this->sharedAxis)
            {
                statsMulti.push_back(obsMulti[static_cast<size_t>(d)]);
            }
        }
        const int64_t si = RavelIndex(statsMulti, statsShape);
        out.values[static_cast<size_t>(oi)] =
            (obs.values[static_cast<size_t>(oi)] - mean[static_cast<size_t>(si)])
            / std::sqrt(var[static_cast<size_t>(si)] + this->epsilon);
    }
    return out;
}

Tensor NormalizeObservation::Mean() const
{
    return this->stats.Mean();
}

Tensor NormalizeObservation::Var() const
{
    return this->stats.Var();
}

int64_t NormalizeObservation::Count() const
{
    return this->stats.Count();
}

double NormalizeObservation::Epsilon() const
{
    return this->epsilon;
}

// ---------------------------------------------------------------- ScaleReward --

ScaleReward::ScaleReward(double gammaInit, double epsilonInit)
    : stats({}), rewardTrace(0.0), gamma(gammaInit), epsilon(epsilonInit)
{
}

double ScaleReward::Scale(double reward, bool terminated, bool truncated)
{
    this->rewardTrace = this->rewardTrace * this->gamma + reward;
    Tensor traceTensor({this->rewardTrace}, {});
    this->stats.Update(traceTensor);
    const double scaled = reward / std::sqrt(this->stats.Var().values[0] + this->epsilon);
    if (terminated || truncated)
    {
        this->rewardTrace = 0.0;
    }
    return scaled;
}

double ScaleReward::RewardTrace() const
{
    return this->rewardTrace;
}

double ScaleReward::Var() const
{
    return this->stats.Var().values[0];
}

double ScaleReward::Mean() const
{
    return this->stats.Mean().values[0];
}

int64_t ScaleReward::Count() const
{
    return this->stats.Count();
}

} // namespace streamx
