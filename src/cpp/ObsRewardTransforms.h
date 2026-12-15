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
// see StreamXLayers.h.
//

#ifndef STREAMX_OBS_REWARD_TRANSFORMS_H
#define STREAMX_OBS_REWARD_TRANSFORMS_H

#include "StreamXLayers.h"

#include <cstdint>
#include <vector>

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

} // namespace streamx

#endif // STREAMX_OBS_REWARD_TRANSFORMS_H
