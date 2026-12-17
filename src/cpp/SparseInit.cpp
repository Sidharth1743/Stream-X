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
// Precision: double (float64); see StreamXLayers.cpp.
//

#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace streamx
{

std::vector<double> SparseInit(std::vector<Linear*> linears, std::vector<Conv2d*> convs,
                               double targetSparsity, const std::string& initType = "uniform",
                               std::optional<uint64_t> seed = std::nullopt,
                               double minDensity = 0.0, double maxDensity = 1.0,
                               int64_t minActive = 0);

namespace
{
struct LayerInfo
{
    Tensor* weight;
    Tensor* bias; // may be null (never for our layers, but kept explicit)
    int64_t fanIn;
    int64_t fanOut;
    int64_t paramCount;
};

// Re-initialize every row and zero ceil(sparsity * row_width) random
// positions per row, exactly like _apply_row_sparsity in the reference.
void ApplyRowSparsity(Tensor* weight, double layerSparsity, const std::string& initType, std::mt19937_64& rng,
                      int64_t minActive)
{
    if (!(layerSparsity >= 0.0 && layerSparsity < 1.0))
    {
        throw std::invalid_argument("layer_sparsity must be in [0,1)");
    }
    int64_t rows = 0;
    int64_t rowWidth = 0;
    if (weight->shape.size() == 2)
    {
        rows = weight->shape[0];
        rowWidth = weight->shape[1];
    }
    else if (weight->shape.size() == 4)
    {
        rows = weight->shape[0];
        rowWidth = weight->shape[1] * weight->shape[2] * weight->shape[3];
    }
    else
    {
        throw std::invalid_argument("Only 2D (Linear) and 4D (Conv2d) tensors are supported");
    }

    const double scale = std::sqrt(1.0 / static_cast<double>(rowWidth));
    if (initType == "uniform")
    {
        std::uniform_real_distribution<double> dist(-scale, scale);
        for (double& v : weight->values)
        {
            v = dist(rng);
        }
    }
    else if (initType == "normal")
    {
        std::normal_distribution<double> dist(0.0, scale);
        for (double& v : weight->values)
        {
            v = dist(rng);
        }
    }
    else
    {
        throw std::invalid_argument("Unknown initialization type");
    }

    int64_t numZeros = static_cast<int64_t>(std::ceil(layerSparsity * static_cast<double>(rowWidth)));
    if (minActive > 0)
    {
        numZeros = std::min(numZeros, std::max<int64_t>(0, rowWidth - minActive));
    }

    // randperm(row_width)[:num_zeros] equivalent: shuffle index vector and
    // take the first numZeros as the positions to zero.
    std::vector<int64_t> perm(static_cast<size_t>(rowWidth));
    for (int64_t r = 0; r < rows; r++)
    {
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        double* row = weight->values.data() + static_cast<size_t>(r * rowWidth);
        for (int64_t z = 0; z < numZeros; z++)
        {
            row[perm[static_cast<size_t>(z)]] = 0.0;
        }
    }
}
} // namespace

std::vector<double> SparseInit(std::vector<Linear*> linears, std::vector<Conv2d*> convs,
                               double targetSparsity, const std::string& initType,
                               std::optional<uint64_t> seed,
                               double minDensity, double maxDensity, int64_t minActive)
{
    if (!(targetSparsity >= 0.0 && targetSparsity < 1.0))
    {
        throw std::invalid_argument("target_sparsity must be in [0,1)");
    }

    // _layer_infos: Linear and Conv2d weights only, in the given order.
    std::vector<LayerInfo> infos;
    infos.reserve(linears.size() + convs.size());
    for (Linear* layer : linears)
    {
        Tensor* w = layer->WeightTensor();
        infos.push_back(LayerInfo{w, layer->BiasTensor(), w->shape[1], w->shape[0], w->Numel()});
    }
    for (Conv2d* layer : convs)
    {
        Tensor* w = layer->WeightTensor();
        infos.push_back(LayerInfo{w, layer->BiasTensor(), w->shape[1], w->shape[0] + w->shape[2] + w->shape[3],
                                  w->Numel()});
    }
    if (infos.empty())
    {
        return {};
    }

    const int64_t totalCount = std::accumulate(infos.begin(), infos.end(), static_cast<int64_t>(0),
                                               [](int64_t acc, const LayerInfo& info) { return acc + info.paramCount; });
    const double targetNonzeros = (1.0 - targetSparsity) * static_cast<double>(totalCount);

    // ERK allocation: iteratively promote layers to fully dense.
    const size_t n = infos.size();
    std::vector<char> isDense(n, 0);
    size_t remaining = n;
    double epsilon = 0.0;
    while (remaining > 0)
    {
        int64_t nonzerosDense = 0;
        double sumFans = 0.0;
        for (size_t i = 0; i < n; i++)
        {
            if (isDense[i])
            {
                nonzerosDense += infos[i].paramCount;
            }
            else
            {
                sumFans += static_cast<double>(infos[i].fanIn + infos[i].fanOut);
            }
        }
        epsilon = (targetNonzeros - static_cast<double>(nonzerosDense)) / std::max(sumFans, 1e-12);
        bool markedAny = false;
        for (size_t i = 0; i < n; i++)
        {
            if (!isDense[i]
                && epsilon * static_cast<double>(infos[i].fanIn + infos[i].fanOut)
                       / static_cast<double>(infos[i].paramCount)
                   >= 1.0)
            {
                isDense[i] = 1;
                remaining--;
                markedAny = true;
            }
        }
        if (!markedAny)
        {
            break;
        }
    }

    std::mt19937_64 rng(seed.has_value() ? *seed : std::random_device{}());

    std::vector<double> sparsities;
    sparsities.reserve(n);
    for (size_t i = 0; i < n; i++)
    {
        double density;
        if (isDense[i])
        {
            density = 1.0;
        }
        else
        {
            density = epsilon * static_cast<double>(infos[i].fanIn + infos[i].fanOut)
                      / static_cast<double>(infos[i].paramCount);
        }
        density = std::max(minDensity, std::min(density, std::min(maxDensity, 1.0)));
        const double sparsity = 1.0 - density;
        sparsities.push_back(sparsity);

        ApplyRowSparsity(infos[i].weight, sparsity, initType, rng, minActive);
        if (infos[i].bias != nullptr)
        {
            infos[i].bias->Zero();
        }
    }
    return sparsities;
}

} // namespace streamx
