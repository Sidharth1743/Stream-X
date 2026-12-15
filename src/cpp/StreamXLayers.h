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
// Gradient semantics mirror autograd: parameter gradients ACCUMULATE across
// Backward() calls (reset with ZeroGrad(), like optimizer.zero_grad());
// input gradients are per-pass intermediates and are overwritten by each
// Backward() call.
//
// Templated on Scalar: float (classic control, MinAtar) and double (Atari,
// which runs the reference under torch.float64). Explicitly instantiated in
// StreamXLayers.cpp.
//

#ifndef STREAMX_LAYERS_H
#define STREAMX_LAYERS_H

#include <cstdint>
#include <vector>

namespace streamx
{

int64_t NumelOf(const std::vector<int64_t>& shape);

// Row-major dense tensor with an explicit shape. The reference networks use
// up to three dimensions ({C,H,W}); Flatten collapses everything to one.
template <typename Scalar>
class Tensor
{
public:
    std::vector<Scalar> values;
    std::vector<int64_t> shape;

    Tensor();
    explicit Tensor(std::vector<int64_t> shapeInit); // zero-filled
    Tensor(std::vector<Scalar> valuesInit, std::vector<int64_t> shapeInit);

    int64_t Numel() const;
    void Zero();                                   // keep shape, fill with zeros
    void Resize(std::vector<int64_t> shapeInit);   // set shape and fill with zeros
};

// y = x W^T + b. Weight layout {out_features, in_features} row-major,
// matching torch.nn.Linear. Input/output are 1-D ({in_features}/{out_features}).
template <typename Scalar>
class Linear
{
public:
    Linear(int64_t inFeaturesInit, int64_t outFeaturesInit);

    void SetWeight(const std::vector<Scalar>& weightInit); // {out_features * in_features}
    void SetBias(const std::vector<Scalar>& biasInit);     // {out_features}
    std::vector<Scalar> Weight() const;
    std::vector<Scalar> Bias() const;
    std::vector<Scalar> WeightGrad() const;
    std::vector<Scalar> BiasGrad() const;

    void ZeroGrad();
    void Forward(const Tensor<Scalar>& inputInit);
    void Backward(const Tensor<Scalar>& gradOutput);
    Tensor<Scalar> Output() const;
    Tensor<Scalar> InputGrad() const;

private:
    int64_t inFeatures;
    int64_t outFeatures;
    Tensor<Scalar> weight;
    Tensor<Scalar> bias;
    Tensor<Scalar> weightGrad;
    Tensor<Scalar> biasGrad;
    Tensor<Scalar> input;
    Tensor<Scalar> output;
    Tensor<Scalar> inputGrad;
};

// Cross-correlation conv (torch semantics: no kernel flip), square kernel,
// no padding, no dilation. Weight layout {out_channels, in_channels, k, k}
// row-major, matching torch.nn.Conv2d. Input/output are {C,H,W}.
template <typename Scalar>
class Conv2d
{
public:
    Conv2d(int64_t inChannelsInit, int64_t outChannelsInit, int64_t kernelSizeInit, int64_t strideInit);

    void SetWeight(const std::vector<Scalar>& weightInit);
    void SetBias(const std::vector<Scalar>& biasInit);
    std::vector<Scalar> Weight() const;
    std::vector<Scalar> Bias() const;
    std::vector<Scalar> WeightGrad() const;
    std::vector<Scalar> BiasGrad() const;

    void ZeroGrad();
    void Forward(const Tensor<Scalar>& inputInit);
    void Backward(const Tensor<Scalar>& gradOutput);
    Tensor<Scalar> Output() const;
    Tensor<Scalar> InputGrad() const;

private:
    int64_t inChannels;
    int64_t outChannels;
    int64_t kernelSize;
    int64_t stride;
    Tensor<Scalar> weight;
    Tensor<Scalar> bias;
    Tensor<Scalar> weightGrad;
    Tensor<Scalar> biasGrad;
    Tensor<Scalar> input;
    Tensor<Scalar> output;
    Tensor<Scalar> inputGrad;
};

// Layer normalization over the WHOLE tensor as one group (all reference
// usages pass normalized_shape == input shape with elementwise_affine=False).
// Matches torch defaults: biased variance, eps = 1e-5. Forward statistics are
// accumulated in double precision, mirroring ATen's acc_type behavior.
template <typename Scalar>
class LayerNorm
{
public:
    explicit LayerNorm(double epsInit = 1e-5);

    void ZeroGrad(); // no parameters; provided for a uniform layer interface
    void Forward(const Tensor<Scalar>& inputInit);
    void Backward(const Tensor<Scalar>& gradOutput);
    Tensor<Scalar> Output() const;
    Tensor<Scalar> InputGrad() const;

private:
    double eps;
    double mean;
    double rstd;
    Tensor<Scalar> input;
    Tensor<Scalar> output;
    Tensor<Scalar> inputGrad;
};

// y = x > 0 ? x : slope * x (torch default slope = 0.01; x == 0 uses the
// slope branch, exactly like ATen).
template <typename Scalar>
class LeakyReLU
{
public:
    explicit LeakyReLU(double negativeSlopeInit = 0.01);

    void ZeroGrad();
    void Forward(const Tensor<Scalar>& inputInit);
    void Backward(const Tensor<Scalar>& gradOutput);
    Tensor<Scalar> Output() const;
    Tensor<Scalar> InputGrad() const;

private:
    double negativeSlope;
    Tensor<Scalar> input;
    Tensor<Scalar> output;
    Tensor<Scalar> inputGrad;
};

// torch.nn.Softplus: y = x * beta > threshold ? x : log1p(exp(x * beta)) / beta
// with torch defaults beta = 1, threshold = 20. Backward uses the ATen form
// exp(t) / (exp(t) + 1) below the threshold and 1 above it.
template <typename Scalar>
class Softplus
{
public:
    explicit Softplus(double betaInit = 1.0, double thresholdInit = 20.0);

    void ZeroGrad();
    void Forward(const Tensor<Scalar>& inputInit);
    void Backward(const Tensor<Scalar>& gradOutput);
    Tensor<Scalar> Output() const;
    Tensor<Scalar> InputGrad() const;

private:
    double beta;
    double threshold;
    Tensor<Scalar> input;
    Tensor<Scalar> output;
    Tensor<Scalar> inputGrad;
};

// y = tanh(x); backward y' = 1 - y^2.
template <typename Scalar>
class Tanh
{
public:
    Tanh();

    void ZeroGrad();
    void Forward(const Tensor<Scalar>& inputInit);
    void Backward(const Tensor<Scalar>& gradOutput);
    Tensor<Scalar> Output() const;
    Tensor<Scalar> InputGrad() const;

private:
    Tensor<Scalar> input;
    Tensor<Scalar> output;
    Tensor<Scalar> inputGrad;
};

// nn.Flatten(start_dim=0): collapses every dimension into one.
template <typename Scalar>
class Flatten
{
public:
    Flatten();

    void ZeroGrad();
    void Forward(const Tensor<Scalar>& inputInit);
    void Backward(const Tensor<Scalar>& gradOutput);
    Tensor<Scalar> Output() const;
    Tensor<Scalar> InputGrad() const;

private:
    std::vector<int64_t> inputShape;
    Tensor<Scalar> output;
    Tensor<Scalar> inputGrad;
};

// Explicit instantiation declarations: definitions live in StreamXLayers.cpp.
extern template class Tensor<float>;
extern template class Tensor<double>;
extern template class Linear<float>;
extern template class Linear<double>;
extern template class Conv2d<float>;
extern template class Conv2d<double>;
extern template class LayerNorm<float>;
extern template class LayerNorm<double>;
extern template class LeakyReLU<float>;
extern template class LeakyReLU<double>;
extern template class Softplus<float>;
extern template class Softplus<double>;
extern template class Tanh<float>;
extern template class Tanh<double>;
extern template class Flatten<float>;
extern template class Flatten<double>;

} // namespace streamx

#endif // STREAMX_LAYERS_H
