//
// Stream-X: ERK (Erdos-Renyi-Kakade) global-sparsity initialization,
// converted from sparse_init.py.
//
// Algorithm (exactly as in the reference):
//   1. target_nonzeros = (1 - target_sparsity) * total weight params of the
//      given Linear/Conv2d layers (biases are not counted).
//   2. Iteratively promote layers whose ERK density
//      epsilon * (fan_in + fan_out) / param_count >= 1.0 to fully dense,
//      recomputing epsilon after each round for the remaining layers:
//        epsilon = (target_nonzeros - dense_nonzeros) / sum_remaining_fans
//      Fan definitions match the reference:
//        Linear: fan_out = out_features, fan_in = in_features
//        Conv2d: fan_in = in_channels, fan_out = out_channels + k_h + k_w
//   3. Per layer: density = 1.0 (dense) or epsilon * (fan_in + fan_out) /
//      param_count, clamped to [min_density, min(max_density, 1.0)];
//      sparsity = 1 - density.
//   4. Every weight ROW is re-initialized (uniform(-1/sqrt(w), 1/sqrt(w)) or
//      normal(0, 1/sqrt(w)), row = in_features for Linear, in_channels*k*k
//      for Conv2d), then exactly ceil(sparsity * row_width) positions per
//      row are zeroed (a uniform random subset, like randperm[:n]); the
//      min_active cap reduces num_zeros so at least `min_active` entries per
//      row stay active. Biases are zeroed.
//
// Only the RNG differs from the reference by design (std::mt19937_64 vs
// torch's generator): the sparsity ALLOCATION is deterministic and matches
// exactly; the drawn VALUES follow the same distributions. Registered
// layers must outlive nothing in particular here (the call is one-shot),
// but the weights are modified in place.
//
// Returns the per-layer sparsity, ordered [linears..., convs...].
//
// Precision: double (float64); see StreamXLayers.h.
//

#ifndef STREAMX_SPARSE_INIT_H
#define STREAMX_SPARSE_INIT_H

#include "StreamXLayers.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace streamx
{

std::vector<double> SparseInit(std::vector<Linear*> linears, std::vector<Conv2d*> convs,
                               double targetSparsity, const std::string& initType = "uniform",
                               std::optional<uint64_t> seed = std::nullopt,
                               double minDensity = 0.0, double maxDensity = 1.0,
                               int64_t minActive = 0);

} // namespace streamx

#endif // STREAMX_SPARSE_INIT_H
