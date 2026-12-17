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
// The native core stores tensors and computes updates in float32.
//
// Gradient semantics mirror autograd: parameter gradients ACCUMULATE across
// Backward() calls (reset with ZeroGrad(), like optimizer.zero_grad());
// input gradients are per-pass intermediates and are overwritten by each
// Backward() call.
//

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <utility>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// Backward passes reproduce PyTorch autograd math exactly:
//   Linear:    dx = W^T dy; dW = dy x^T; db = dy
//   Conv2d:    dW[c_o,c_i,u,v] = sum_{i,j} dy[c_o,i,j] * x[c_i,i*s+u,j*s+v]
//              db[c_o]         = sum_{i,j} dy[c_o,i,j]
//              dx[c_i,y,x]     = sum over overlapping (i,j,u,v) of
//                                dy[c_o,i,j] * W[c_o,c_i,u,v]
//   LayerNorm: with xhat = (x - mean) * rstd, rstd = 1/sqrt(var_biased + eps):
//              dx = rstd * (dy - mean(dy) - xhat * mean(dy * xhat))
//   LeakyReLU: dx = dy * (x > 0 ? 1 : slope)
//   Softplus:  dx = dy * (x*beta > threshold ? 1 : exp(t)/(exp(t)+1)), t = beta*x
//   Tanh:      dx = dy * (1 - y^2)
//   Flatten:   reshape

namespace streamx
{

int64_t NumelOf(const std::vector<int64_t>& shape);

// Row-major dense tensor with an explicit shape. The reference networks use
// up to three dimensions ({C,H,W}); Flatten collapses everything to one.
class Tensor
{
public:
    std::vector<float> values;
    std::vector<int64_t> shape;

    Tensor();
    explicit Tensor(std::vector<int64_t> shapeInit); // zero-filled
    Tensor(std::vector<float> valuesInit, std::vector<int64_t> shapeInit);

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
    void ForwardPacked(const float* input, float* output) const;

public:
    Linear(int64_t inFeaturesInit, int64_t outFeaturesInit);

    void SetWeight(const std::vector<float>& weightInit); // {out_features * in_features}
    void SetBias(const std::vector<float>& biasInit);     // {out_features}
    std::vector<float> Weight() const;
    std::vector<float> Bias() const;
    std::vector<float> WeightGrad() const;
    std::vector<float> BiasGrad() const;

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

    void SetWeight(const std::vector<float>& weightInit);
    void SetBias(const std::vector<float>& biasInit);
    std::vector<float> Weight() const;
    std::vector<float> Bias() const;
    std::vector<float> WeightGrad() const;
    std::vector<float> BiasGrad() const;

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
    explicit LayerNorm(float epsInit = 1e-5f);

    void ZeroGrad(); // no parameters; provided for a uniform layer interface
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

private:
    float eps;
    float mean;
    float rstd;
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
    explicit LeakyReLU(float negativeSlopeInit = 0.01f);

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

private:
    float negativeSlope;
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
    explicit Softplus(float betaInit = 1.0f, float thresholdInit = 20.0f);

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

private:
    float beta;
    float threshold;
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

int64_t NumelOf(const std::vector<int64_t>& shape)
{
    int64_t numel = 1;
    for (int64_t dim : shape)
    {
        numel *= dim;
    }
    return numel;
}

// ---------------------------------------------------------------- Tensor --

Tensor::Tensor()
{
}

Tensor::Tensor(std::vector<int64_t> shapeInit)
    : shape(std::move(shapeInit))
{
    this->values.assign(static_cast<size_t>(NumelOf(this->shape)), 0.0f);
}

Tensor::Tensor(std::vector<float> valuesInit, std::vector<int64_t> shapeInit)
    : values(std::move(valuesInit)), shape(std::move(shapeInit))
{
    if (static_cast<int64_t>(this->values.size()) != NumelOf(this->shape))
    {
        throw std::invalid_argument("Tensor: values size does not match shape");
    }
}

int64_t Tensor::Numel() const
{
    return NumelOf(this->shape);
}

void Tensor::Zero()
{
    std::fill(this->values.begin(), this->values.end(), 0.0f);
}

void Tensor::Resize(std::vector<int64_t> shapeInit)
{
    this->shape = std::move(shapeInit);
    this->values.assign(static_cast<size_t>(NumelOf(this->shape)), 0.0f);
}

// ---------------------------------------------------------------- Linear --

Linear::Linear(int64_t inFeaturesInit, int64_t outFeaturesInit)
    : inFeatures(inFeaturesInit), outFeatures(outFeaturesInit)
{
    if (this->inFeatures <= 0 || this->outFeatures <= 0)
    {
        throw std::invalid_argument("Linear: feature counts must be positive");
    }
    // Zero-filled on purpose: sparse_init re-initializes every weight in the
    // reference implementation.
    this->weight.Resize({this->outFeatures, this->inFeatures});
    this->bias.Resize({this->outFeatures});
    this->weightGrad.Resize({this->outFeatures, this->inFeatures});
    this->biasGrad.Resize({this->outFeatures});
}

size_t Linear::WeightIndex(int64_t row, int64_t column) const
{
    if (this->packed)
    {
        return static_cast<size_t>((row / packedRows * this->inFeatures + column) * packedRows
                                   + row % packedRows);
    }
    return static_cast<size_t>(row * this->inFeatures + column);
}

void Linear::PackWeights()
{
#if defined(__AVX2__)
    if (this->packed || this->outFeatures % packedRows != 0 || this->inFeatures % 8 != 0)
    {
        return;
    }
    const std::vector<float> rowMajor = this->weight.values;
    this->packed = true;
    this->SetWeight(rowMajor);
#endif
}

#if defined(__AVX2__)
void Linear::ForwardPacked(const float* inputValues, float* outputValues) const
{
    const float* weights = this->weight.values.data();
    const float* biases = this->bias.values.data();
    for (int64_t row = 0; row < this->outFeatures; row += packedRows)
    {
        __m256 sum0 = _mm256_loadu_ps(biases + row);
        __m256 sum1 = _mm256_loadu_ps(biases + row + 8);
        // Each lane is a separate output. Add its terms in input-column order.
        for (int64_t column = 0; column < this->inFeatures; ++column)
        {
            const __m256 x = _mm256_set1_ps(inputValues[column]);
            sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(_mm256_loadu_ps(weights), x));
            sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(_mm256_loadu_ps(weights + 8), x));
            weights += packedRows;
        }
        _mm256_storeu_ps(outputValues + row, sum0);
        _mm256_storeu_ps(outputValues + row + 8, sum1);
    }
}

#endif

void Linear::SetWeight(const std::vector<float>& weightInit)
{
    if (static_cast<int64_t>(weightInit.size()) != NumelOf(this->weight.shape))
    {
        throw std::invalid_argument("Linear::SetWeight: wrong size");
    }
    if (!this->packed)
    {
        this->weight.values = weightInit;
        return;
    }
    for (int64_t row = 0; row < this->outFeatures; ++row)
    {
        for (int64_t column = 0; column < this->inFeatures; ++column)
        {
            this->weight.values[this->WeightIndex(row, column)] =
                weightInit[static_cast<size_t>(row * this->inFeatures + column)];
        }
    }
}

void Linear::SetBias(const std::vector<float>& biasInit)
{
    if (static_cast<int64_t>(biasInit.size()) != NumelOf(this->bias.shape))
    {
        throw std::invalid_argument("Linear::SetBias: wrong size");
    }
    this->bias.values = biasInit;
}

std::vector<float> Linear::Weight() const
{
    if (!this->packed)
    {
        return this->weight.values;
    }
    std::vector<float> rowMajor(this->weight.values.size());
    for (int64_t row = 0; row < this->outFeatures; ++row)
    {
        for (int64_t column = 0; column < this->inFeatures; ++column)
        {
            rowMajor[static_cast<size_t>(row * this->inFeatures + column)] =
                this->weight.values[this->WeightIndex(row, column)];
        }
    }
    return rowMajor;
}

std::vector<float> Linear::Bias() const
{
    return this->bias.values;
}

std::vector<float> Linear::WeightGrad() const
{
    return this->weightGrad.values;
}

std::vector<float> Linear::BiasGrad() const
{
    return this->biasGrad.values;
}

void Linear::ZeroGrad()
{
    this->weightGrad.Zero();
    this->biasGrad.Zero();
}

void Linear::Forward(const Tensor& inputInit)
{
    if (inputInit.shape.size() != 1 || inputInit.Numel() != this->inFeatures)
    {
        throw std::invalid_argument("Linear::Forward: input must be 1-D of size in_features");
    }
    this->input = inputInit;
    if (this->output.shape.empty())
    {
        this->output.Resize({this->outFeatures});
    }

    const float* x = this->input.values.data();
    const float* w = this->weight.values.data();
    const float* b = this->bias.values.data();
    float* y = this->output.values.data();
#if defined(__AVX2__)
    if (this->packed)
    {
        this->ForwardPacked(x, y);
        return;
    }
#endif
    for (int64_t o = 0; o < this->outFeatures; o++)
    {
        float acc = b[o];
        const float* wRow = w + static_cast<size_t>(o * this->inFeatures);
        for (int64_t i = 0; i < this->inFeatures; i++)
        {
            acc += wRow[i] * x[i];
        }
        y[o] = acc;
    }
}

void Linear::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape.size() != 1 || gradOutput.Numel() != this->outFeatures)
    {
        throw std::invalid_argument("Linear::Backward: grad_output must be 1-D of size out_features");
    }
    if (this->input.values.empty())
    {
        throw std::logic_error("Linear::Backward called before Forward");
    }
    if (this->inputGrad.shape.empty())
    {
        this->inputGrad.Resize({this->inFeatures});
    }
    else
    {
        this->inputGrad.Zero();
    }

    const float* dy = gradOutput.values.data();
    const float* x = this->input.values.data();
    const float* w = this->weight.values.data();
    float* dw = this->weightGrad.values.data();
    float* db = this->biasGrad.values.data();
    float* dx = this->inputGrad.values.data();

    if (this->packed)
    {
        // Packed layout: read weights through WeightIndex. weightGrad stays
        // row-major (for packed layers it is only ever written here as
        // pollution — the fused kernel bypasses it — so its layout does not
        // affect the algorithm; only the input gradient matters here).
        for (int64_t o = 0; o < this->outFeatures; o++)
        {
            db[o] += dy[o];
            const float dyo = dy[o];
            for (int64_t i = 0; i < this->inFeatures; i++)
            {
                dw[static_cast<size_t>(o * this->inFeatures + i)] += dyo * x[i];
                dx[i] += w[static_cast<size_t>(this->WeightIndex(o, i))] * dyo;
            }
        }
        return;
    }

    for (int64_t o = 0; o < this->outFeatures; o++)
    {
        db[o] += dy[o];
        const size_t wOffset = static_cast<size_t>(o * this->inFeatures);
        const float dyo = dy[o];
        for (int64_t i = 0; i < this->inFeatures; i++)
        {
            dw[wOffset + static_cast<size_t>(i)] += dyo * x[i];
            dx[i] += w[wOffset + static_cast<size_t>(i)] * dyo;
        }
    }
}

Tensor Linear::Output() const
{
    return this->output;
}

Tensor Linear::InputGrad() const
{
    return this->inputGrad;
}

Tensor* Linear::WeightTensor()
{
    return &this->weight;
}

Tensor* Linear::BiasTensor()
{
    return &this->bias;
}

Tensor* Linear::WeightGradTensor()
{
    return &this->weightGrad;
}

Tensor* Linear::BiasGradTensor()
{
    return &this->biasGrad;
}

std::vector<int64_t> Linear::WeightShape() const
{
    return this->weight.shape;
}

// ---------------------------------------------------------------- Conv2d --

Conv2d::Conv2d(int64_t inChannelsInit, int64_t outChannelsInit, int64_t kernelSizeInit, int64_t strideInit)
    : inChannels(inChannelsInit), outChannels(outChannelsInit), kernelSize(kernelSizeInit), stride(strideInit)
{
    if (this->inChannels <= 0 || this->outChannels <= 0 || this->kernelSize <= 0 || this->stride <= 0)
    {
        throw std::invalid_argument("Conv2d: channels, kernel size and stride must be positive");
    }
    this->weight.Resize({this->outChannels, this->inChannels, this->kernelSize, this->kernelSize});
    this->bias.Resize({this->outChannels});
    this->weightGrad.Resize({this->outChannels, this->inChannels, this->kernelSize, this->kernelSize});
    this->biasGrad.Resize({this->outChannels});
}

void Conv2d::SetWeight(const std::vector<float>& weightInit)
{
    if (static_cast<int64_t>(weightInit.size()) != NumelOf(this->weight.shape))
    {
        throw std::invalid_argument("Conv2d::SetWeight: wrong size");
    }
    this->weight.values = weightInit;
}

void Conv2d::SetBias(const std::vector<float>& biasInit)
{
    if (static_cast<int64_t>(biasInit.size()) != NumelOf(this->bias.shape))
    {
        throw std::invalid_argument("Conv2d::SetBias: wrong size");
    }
    this->bias.values = biasInit;
}

std::vector<float> Conv2d::Weight() const
{
    return this->weight.values;
}

std::vector<float> Conv2d::Bias() const
{
    return this->bias.values;
}

std::vector<float> Conv2d::WeightGrad() const
{
    return this->weightGrad.values;
}

std::vector<float> Conv2d::BiasGrad() const
{
    return this->biasGrad.values;
}

void Conv2d::ZeroGrad()
{
    this->weightGrad.Zero();
    this->biasGrad.Zero();
}

void Conv2d::Forward(const Tensor& inputInit)
{
    if (inputInit.shape.size() != 3 || inputInit.shape[0] != this->inChannels)
    {
        throw std::invalid_argument("Conv2d::Forward: input must be {in_channels, H, W}");
    }
    const int64_t inH = inputInit.shape[1];
    const int64_t inW = inputInit.shape[2];
    if (inH < this->kernelSize || inW < this->kernelSize)
    {
        throw std::invalid_argument("Conv2d::Forward: input smaller than kernel");
    }
    this->input = inputInit;
    const int64_t outH = (inH - this->kernelSize) / this->stride + 1;
    const int64_t outW = (inW - this->kernelSize) / this->stride + 1;
    this->output.Resize({this->outChannels, outH, outW});

    const float* x = this->input.values.data();
    const float* w = this->weight.values.data();
    const float* b = this->bias.values.data();
    float* y = this->output.values.data();
    for (int64_t co = 0; co < this->outChannels; co++)
    {
        for (int64_t i = 0; i < outH; i++)
        {
            for (int64_t j = 0; j < outW; j++)
            {
                float acc = b[co];
                for (int64_t ci = 0; ci < this->inChannels; ci++)
                {
                    for (int64_t u = 0; u < this->kernelSize; u++)
                    {
                        const int64_t yCoord = i * this->stride + u;
                        for (int64_t v = 0; v < this->kernelSize; v++)
                        {
                            const int64_t xCoord = j * this->stride + v;
                            const size_t wIndex = static_cast<size_t>(((co * this->inChannels + ci) * this->kernelSize + u) * this->kernelSize + v);
                            const size_t xIndex = static_cast<size_t>((ci * inH + yCoord) * inW + xCoord);
                            acc += w[wIndex] * x[xIndex];
                        }
                    }
                }
                y[static_cast<size_t>((co * outH + i) * outW + j)] = acc;
            }
        }
    }
}

void Conv2d::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("Conv2d::Backward: grad_output shape does not match output");
    }
    if (this->input.values.empty())
    {
        throw std::logic_error("Conv2d::Backward called before Forward");
    }
    const int64_t inH = this->input.shape[1];
    const int64_t inW = this->input.shape[2];
    const int64_t outH = this->output.shape[1];
    const int64_t outW = this->output.shape[2];
    this->inputGrad.Resize(this->input.shape);

    const float* dy = gradOutput.values.data();
    const float* x = this->input.values.data();
    const float* w = this->weight.values.data();
    float* dw = this->weightGrad.values.data();
    float* db = this->biasGrad.values.data();
    float* dx = this->inputGrad.values.data();

    for (int64_t co = 0; co < this->outChannels; co++)
    {
        for (int64_t i = 0; i < outH; i++)
        {
            for (int64_t j = 0; j < outW; j++)
            {
                const float g = dy[static_cast<size_t>((co * outH + i) * outW + j)];
                db[co] += g;
                for (int64_t ci = 0; ci < this->inChannels; ci++)
                {
                    for (int64_t u = 0; u < this->kernelSize; u++)
                    {
                        const int64_t yCoord = i * this->stride + u;
                        for (int64_t v = 0; v < this->kernelSize; v++)
                        {
                            const int64_t xCoord = j * this->stride + v;
                            const size_t wIndex = static_cast<size_t>(((co * this->inChannels + ci) * this->kernelSize + u) * this->kernelSize + v);
                            const size_t xIndex = static_cast<size_t>((ci * inH + yCoord) * inW + xCoord);
                            dw[wIndex] += g * x[xIndex];
                            dx[xIndex] += g * w[wIndex];
                        }
                    }
                }
            }
        }
    }
}

Tensor Conv2d::Output() const
{
    return this->output;
}

Tensor Conv2d::InputGrad() const
{
    return this->inputGrad;
}

Tensor* Conv2d::WeightTensor()
{
    return &this->weight;
}

Tensor* Conv2d::BiasTensor()
{
    return &this->bias;
}

Tensor* Conv2d::WeightGradTensor()
{
    return &this->weightGrad;
}

Tensor* Conv2d::BiasGradTensor()
{
    return &this->biasGrad;
}

std::vector<int64_t> Conv2d::WeightShape() const
{
    return this->weight.shape;
}

// ------------------------------------------------------------- LayerNorm --

LayerNorm::LayerNorm(float epsInit)
    : eps(epsInit), mean(0.0f), rstd(1.0f)
{
    if (this->eps < 0.0f)
    {
        throw std::invalid_argument("LayerNorm: eps must be non-negative");
    }
}

void LayerNorm::ZeroGrad()
{
    // No learnable parameters (elementwise_affine=False everywhere in the
    // reference); nothing to reset.
}

void LayerNorm::Forward(const Tensor& inputInit)
{
    const int64_t n = inputInit.Numel();
    if (n <= 0)
    {
        throw std::invalid_argument("LayerNorm::Forward: empty input");
    }
    this->input = inputInit;
    this->output.shape = this->input.shape;
    this->output.values.resize(static_cast<size_t>(n));

    float sum = 0.0f;
    for (int64_t i = 0; i < n; i++)
    {
        sum += this->input.values[static_cast<size_t>(i)];
    }
    this->mean = sum / static_cast<float>(n);
    float m2 = 0.0f;
    for (int64_t i = 0; i < n; i++)
    {
        const float diff = this->input.values[static_cast<size_t>(i)] - this->mean;
        m2 += diff * diff;
    }
    const float var = m2 / static_cast<float>(n); // biased, like torch
    this->rstd = 1.0f / std::sqrt(var + this->eps);

    float* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        y[i] = (this->input.values[static_cast<size_t>(i)] - this->mean) * this->rstd;
    }
}

void LayerNorm::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("LayerNorm::Backward: grad_output shape does not match output");
    }
    if (this->input.values.empty())
    {
        throw std::logic_error("LayerNorm::Backward called before Forward");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.shape = this->input.shape;
    this->inputGrad.values.resize(static_cast<size_t>(n));

    const float* x = this->input.values.data();
    const float* dy = gradOutput.values.data();
    float* dx = this->inputGrad.values.data();

    // Reductions of dy and dy * xhat.
    float sumDy = 0.0f;
    float sumDyXhat = 0.0f;
    for (int64_t i = 0; i < n; i++)
    {
        const float xhat = (x[i] - this->mean) * this->rstd;
        sumDy += dy[i];
        sumDyXhat += dy[i] * xhat;
    }
    const float meanDy = sumDy / static_cast<float>(n);
    const float meanDyXhat = sumDyXhat / static_cast<float>(n);

    // dx_i = rstd * (dy_i - mean(dy) - xhat_i * mean(dy * xhat))
    for (int64_t i = 0; i < n; i++)
    {
        const float xhat = (x[i] - this->mean) * this->rstd;
        dx[i] = (dy[i] - meanDy - xhat * meanDyXhat) * this->rstd;
    }
}

Tensor LayerNorm::Output() const
{
    return this->output;
}

Tensor LayerNorm::InputGrad() const
{
    return this->inputGrad;
}

// ------------------------------------------------------------- LeakyReLU --

LeakyReLU::LeakyReLU(float negativeSlopeInit)
    : negativeSlope(negativeSlopeInit)
{
}

void LeakyReLU::ZeroGrad()
{
}

void LeakyReLU::Forward(const Tensor& inputInit)
{
    this->input = inputInit;
    const int64_t n = this->input.Numel();
    this->output.shape = this->input.shape;
    this->output.values.resize(static_cast<size_t>(n));
    const float* x = this->input.values.data();
    float* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        y[i] = x[i] > 0.0f ? x[i] : this->negativeSlope * x[i];
    }
}

void LeakyReLU::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("LeakyReLU::Backward: grad_output shape does not match output");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.shape = this->input.shape;
    this->inputGrad.values.resize(static_cast<size_t>(n));
    const float* x = this->input.values.data();
    const float* dy = gradOutput.values.data();
    float* dx = this->inputGrad.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        dx[i] = x[i] > 0.0f ? dy[i] : this->negativeSlope * dy[i];
    }
}

Tensor LeakyReLU::Output() const
{
    return this->output;
}

Tensor LeakyReLU::InputGrad() const
{
    return this->inputGrad;
}

// -------------------------------------------------------------- Softplus --

Softplus::Softplus(float betaInit, float thresholdInit)
    : beta(betaInit), threshold(thresholdInit)
{
}

void Softplus::ZeroGrad()
{
}

void Softplus::Forward(const Tensor& inputInit)
{
    this->input = inputInit;
    this->output.Resize(this->input.shape);
    const int64_t n = this->input.Numel();
    const float* x = this->input.values.data();
    float* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        const float t = this->beta * x[i];
        if (t > this->threshold)
        {
            y[i] = x[i]; // linear branch, exactly like ATen
        }
        else
        {
            y[i] = std::log1p(std::exp(t)) / this->beta;
        }
    }
}

void Softplus::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("Softplus::Backward: grad_output shape does not match output");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.Resize(this->input.shape);
    const float* x = this->input.values.data();
    const float* dy = gradOutput.values.data();
    float* dx = this->inputGrad.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        const float t = this->beta * x[i];
        if (t > this->threshold)
        {
            dx[i] = dy[i];
        }
        else
        {
            const float expT = std::exp(t);
            dx[i] = dy[i] * expT / (expT + 1.0f);
        }
    }
}

Tensor Softplus::Output() const
{
    return this->output;
}

Tensor Softplus::InputGrad() const
{
    return this->inputGrad;
}

// ------------------------------------------------------------------ Tanh --

Tanh::Tanh()
{
}

void Tanh::ZeroGrad()
{
}

void Tanh::Forward(const Tensor& inputInit)
{
    this->input = inputInit;
    this->output.Resize(this->input.shape);
    const int64_t n = this->input.Numel();
    const float* x = this->input.values.data();
    float* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        y[i] = std::tanh(x[i]);
    }
}

void Tanh::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("Tanh::Backward: grad_output shape does not match output");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.Resize(this->input.shape);
    const float* dy = gradOutput.values.data();
    const float* y = this->output.values.data();
    float* dx = this->inputGrad.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        dx[i] = dy[i] * (1.0f - y[i] * y[i]);
    }
}

Tensor Tanh::Output() const
{
    return this->output;
}

Tensor Tanh::InputGrad() const
{
    return this->inputGrad;
}

// --------------------------------------------------------------- Flatten --

Flatten::Flatten()
{
}

void Flatten::ZeroGrad()
{
}

void Flatten::Forward(const Tensor& inputInit)
{
    this->inputShape = inputInit.shape;
    this->output.Resize({inputInit.Numel()});
    this->output.values = inputInit.values;
}

void Flatten::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape.size() != 1 || gradOutput.Numel() != NumelOf(this->inputShape))
    {
        throw std::invalid_argument("Flatten::Backward: grad_output must be 1-D of the input numel");
    }
    this->inputGrad.Resize(this->inputShape);
    this->inputGrad.values = gradOutput.values;
}

Tensor Flatten::Output() const
{
    return this->output;
}

Tensor Flatten::InputGrad() const
{
    return this->inputGrad;
}

} // namespace streamx
