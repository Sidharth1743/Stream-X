//
// Stream-X: neural-network building blocks for the Stream-X algorithms.
//
// Converted from the PyTorch layers used by the streaming-drl reference:
//   nn.Linear, nn.Conv2d (square kernel, stride, no padding, no dilation),
//   nn.LayerNorm(elementwise_affine=False), F.leaky_relu (slope 0.01),
//   F.softplus (beta 1, threshold 20), torch.tanh, nn.Flatten(start_dim=0).
//
// Reference-network properties this header relies on (verified against
// stream_td*.py / stream_q*.py / stream_sarsa*.py / stream_ac_*.py /
// stream_rac_continuous.py):
//   - a single unbatched sample per step, so Conv2d maps {C,H,W} ->
//     {C_out,H_out,W_out} and LayerNorm always normalizes the whole tensor
//     as ONE group (normalized_shape == input shape in every usage);
//   - LayerNorm has no learnable affine parameters anywhere;
//   - every weight matrix is re-initialized by sparse_init, so layers start
//     zero-filled here and never initialize randomly.
//
// Precision decision (project-wide): all core math runs in double (float64).
// The Atari reference scripts already run under torch.float64; the
// classic-control and MinAtar reference scripts use torch.float32 but are
// algorithmically identical, so float64 gives machine-precision parity
// everywhere.
//
// Gradient semantics mirror autograd: parameter gradients ACCUMULATE across
// Backward() calls (reset with ZeroGrad(), like optimizer.zero_grad());
// input gradients are per-pass intermediates and are overwritten by each
// Backward() call.
//

#ifndef STREAMX_LAYERS_H
#define STREAMX_LAYERS_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace streamx
{

int64_t NumelOf(const std::vector<int64_t>& shape);

// Row-major dense tensor with an explicit shape. The reference networks use
// up to three dimensions ({C,H,W}); Flatten collapses everything to one.
class Tensor
{
public:
    std::vector<double> values;
    std::vector<int64_t> shape;

    Tensor();
    explicit Tensor(std::vector<int64_t> shapeInit); // zero-filled
    Tensor(std::vector<double> valuesInit, std::vector<int64_t> shapeInit);

    int64_t Numel() const;
    void Zero();                                   // keep shape, fill with zeros
    void Resize(std::vector<int64_t> shapeInit);   // set shape and fill with zeros
};

// y = x W^T + b. Weight layout {out_features, in_features} row-major,
// matching torch.nn.Linear. Input/output are 1-D ({in_features}/{out_features}).
class Linear
{
    friend class StreamQ;
    friend class StreamSARSA;
    friend class StreamingOptimizer;

    static constexpr int64_t packedRows = 16;
    bool packed = false;
    void PackWeights();
    size_t WeightIndex(int64_t row, int64_t column) const;
    void ForwardPacked(const double* input, double* output) const;
    void BackwardInput(const Tensor& gradOutput);

public:
    Linear(int64_t inFeaturesInit, int64_t outFeaturesInit);

    void SetWeight(const std::vector<double>& weightInit); // {out_features * in_features}
    void SetBias(const std::vector<double>& biasInit);     // {out_features}
    std::vector<double> Weight() const;
    std::vector<double> Bias() const;
    std::vector<double> WeightGrad() const;
    std::vector<double> BiasGrad() const;

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

    // Raw views for optimizer registration (StreamingOptimizer updates these
    // in place). Weight/Bias return the parameter tensors; *GradTensor the
    // matching gradient tensors. Shapes: weight {out, in}, bias {out}.
    Tensor* WeightTensor();
    Tensor* BiasTensor();
    Tensor* WeightGradTensor();
    Tensor* BiasGradTensor();
    std::vector<int64_t> WeightShape() const;

private:
    int64_t inFeatures;
    int64_t outFeatures;
    Tensor weight;
    Tensor bias;
    Tensor weightGrad;
    Tensor biasGrad;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
};

// Cross-correlation conv (torch semantics: no kernel flip), square kernel,
// no padding, no dilation. Weight layout {out_channels, in_channels, k, k}
// row-major, matching torch.nn.Conv2d. Input/output are {C,H,W}.
class Conv2d
{
public:
    Conv2d(int64_t inChannelsInit, int64_t outChannelsInit, int64_t kernelSizeInit, int64_t strideInit);

    void SetWeight(const std::vector<double>& weightInit);
    void SetBias(const std::vector<double>& biasInit);
    std::vector<double> Weight() const;
    std::vector<double> Bias() const;
    std::vector<double> WeightGrad() const;
    std::vector<double> BiasGrad() const;

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

    // Raw views for optimizer registration (see Linear above).
    // Shapes: weight {out_c, in_c, k, k}, bias {out_c}.
    Tensor* WeightTensor();
    Tensor* BiasTensor();
    Tensor* WeightGradTensor();
    Tensor* BiasGradTensor();
    std::vector<int64_t> WeightShape() const;

private:
    int64_t inChannels;
    int64_t outChannels;
    int64_t kernelSize;
    int64_t stride;
    Tensor weight;
    Tensor bias;
    Tensor weightGrad;
    Tensor biasGrad;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
};

// Layer normalization over the WHOLE tensor as one group (all reference
// usages pass normalized_shape == input shape with elementwise_affine=False).
// Matches torch defaults: biased variance, eps = 1e-5.
class LayerNorm
{
    friend class StreamQ;
    friend class StreamSARSA;

public:
    explicit LayerNorm(double epsInit = 1e-5);

    void ZeroGrad(); // no parameters; provided for a uniform layer interface
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

private:
    double eps;
    double mean;
    double rstd;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
};

// y = x > 0 ? x : slope * x (torch default slope = 0.01; x == 0 uses the
// slope branch, exactly like ATen).
class LeakyReLU
{
    friend class StreamQ;
    friend class StreamSARSA;

public:
    explicit LeakyReLU(double negativeSlopeInit = 0.01);

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

private:
    double negativeSlope;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
};

// torch.nn.Softplus: y = x * beta > threshold ? x : log1p(exp(x * beta)) / beta
// with torch defaults beta = 1, threshold = 20. Backward uses the ATen form
// exp(t) / (exp(t) + 1) below the threshold and 1 above it.
class Softplus
{
public:
    explicit Softplus(double betaInit = 1.0, double thresholdInit = 20.0);

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

private:
    double beta;
    double threshold;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
};

// y = tanh(x); backward y' = 1 - y^2.
class Tanh
{
public:
    Tanh();

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

private:
    Tensor input;
    Tensor output;
    Tensor inputGrad;
};

// nn.Flatten(start_dim=0): collapses every dimension into one.
class Flatten
{
public:
    Flatten();

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

private:
    std::vector<int64_t> inputShape;
    Tensor output;
    Tensor inputGrad;
};

} // namespace streamx

#endif // STREAMX_LAYERS_H
