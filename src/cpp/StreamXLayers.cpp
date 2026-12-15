//
// Stream-X: neural-network building blocks (implementation).
//
// Backward passes reproduce PyTorch autograd math exactly:
//   Linear:    dx = W^T dy; dW = dy x^T; db = dy
//   Conv2d:    dW[c_o,c_i,u,v] = sum_{i,j} dy[c_o,i,j] * x[c_i,i*s+u,j*s+v]
//              db[c_o]         = sum_{i,j} dy[c_o,i,j]
//              dx[c_i,y,x]     = sum over overlapping (i,j,u,v) of
//                                dy[c_o,i,j] * W[c_o,c_i,u,v]
//   LayerNorm: with xhat = (x - mean) * rstd, rstd = 1/sqrt(var_biased + eps):
//              dx = rstd * (dy - mean(dy) - xhat * mean(dy * xhat))
//              (mean/var accumulated in double, matching ATen acc_type)
//   LeakyReLU: dx = dy * (x > 0 ? 1 : slope)
//   Softplus:  dx = dy * (x*beta > threshold ? 1 : exp(t)/(exp(t)+1)), t = beta*x
//   Tanh:      dx = dy * (1 - y^2)
//   Flatten:   reshape
//

#include "StreamXLayers.h"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace streamx
{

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

template <typename Scalar>
Tensor<Scalar>::Tensor()
{
}

template <typename Scalar>
Tensor<Scalar>::Tensor(std::vector<int64_t> shapeInit)
    : shape(std::move(shapeInit))
{
    this->values.assign(static_cast<size_t>(NumelOf(this->shape)), static_cast<Scalar>(0));
}

template <typename Scalar>
Tensor<Scalar>::Tensor(std::vector<Scalar> valuesInit, std::vector<int64_t> shapeInit)
    : values(std::move(valuesInit)), shape(std::move(shapeInit))
{
    if (static_cast<int64_t>(this->values.size()) != NumelOf(this->shape))
    {
        throw std::invalid_argument("Tensor: values size does not match shape");
    }
}

template <typename Scalar>
int64_t Tensor<Scalar>::Numel() const
{
    return NumelOf(this->shape);
}

template <typename Scalar>
void Tensor<Scalar>::Zero()
{
    std::fill(this->values.begin(), this->values.end(), static_cast<Scalar>(0));
}

template <typename Scalar>
void Tensor<Scalar>::Resize(std::vector<int64_t> shapeInit)
{
    this->shape = std::move(shapeInit);
    this->values.assign(static_cast<size_t>(NumelOf(this->shape)), static_cast<Scalar>(0));
}

// ---------------------------------------------------------------- Linear --

template <typename Scalar>
Linear<Scalar>::Linear(int64_t inFeaturesInit, int64_t outFeaturesInit)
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

template <typename Scalar>
void Linear<Scalar>::SetWeight(const std::vector<Scalar>& weightInit)
{
    if (static_cast<int64_t>(weightInit.size()) != NumelOf(this->weight.shape))
    {
        throw std::invalid_argument("Linear::SetWeight: wrong size");
    }
    this->weight.values = weightInit;
}

template <typename Scalar>
void Linear<Scalar>::SetBias(const std::vector<Scalar>& biasInit)
{
    if (static_cast<int64_t>(biasInit.size()) != NumelOf(this->bias.shape))
    {
        throw std::invalid_argument("Linear::SetBias: wrong size");
    }
    this->bias.values = biasInit;
}

template <typename Scalar>
std::vector<Scalar> Linear<Scalar>::Weight() const
{
    return this->weight.values;
}

template <typename Scalar>
std::vector<Scalar> Linear<Scalar>::Bias() const
{
    return this->bias.values;
}

template <typename Scalar>
std::vector<Scalar> Linear<Scalar>::WeightGrad() const
{
    return this->weightGrad.values;
}

template <typename Scalar>
std::vector<Scalar> Linear<Scalar>::BiasGrad() const
{
    return this->biasGrad.values;
}

template <typename Scalar>
void Linear<Scalar>::ZeroGrad()
{
    this->weightGrad.Zero();
    this->biasGrad.Zero();
}

template <typename Scalar>
void Linear<Scalar>::Forward(const Tensor<Scalar>& inputInit)
{
    if (inputInit.shape.size() != 1 || inputInit.Numel() != this->inFeatures)
    {
        throw std::invalid_argument("Linear::Forward: input must be 1-D of size in_features");
    }
    this->input = inputInit;
    this->output.Resize({this->outFeatures});

    const Scalar* x = this->input.values.data();
    const Scalar* w = this->weight.values.data();
    const Scalar* b = this->bias.values.data();
    Scalar* y = this->output.values.data();
    for (int64_t o = 0; o < this->outFeatures; o++)
    {
        Scalar acc = b[o];
        const Scalar* wRow = w + static_cast<size_t>(o * this->inFeatures);
        for (int64_t i = 0; i < this->inFeatures; i++)
        {
            acc += wRow[i] * x[i];
        }
        y[o] = acc;
    }
}

template <typename Scalar>
void Linear<Scalar>::Backward(const Tensor<Scalar>& gradOutput)
{
    if (gradOutput.shape.size() != 1 || gradOutput.Numel() != this->outFeatures)
    {
        throw std::invalid_argument("Linear::Backward: grad_output must be 1-D of size out_features");
    }
    if (this->input.values.empty())
    {
        throw std::logic_error("Linear::Backward called before Forward");
    }
    this->inputGrad.Resize(this->input.shape);

    const Scalar* dy = gradOutput.values.data();
    const Scalar* x = this->input.values.data();
    const Scalar* w = this->weight.values.data();
    Scalar* dw = this->weightGrad.values.data();
    Scalar* db = this->biasGrad.values.data();
    Scalar* dx = this->inputGrad.values.data();

    for (int64_t o = 0; o < this->outFeatures; o++)
    {
        db[o] += dy[o];
        const size_t wOffset = static_cast<size_t>(o * this->inFeatures);
        const Scalar dyo = dy[o];
        for (int64_t i = 0; i < this->inFeatures; i++)
        {
            dw[wOffset + static_cast<size_t>(i)] += dyo * x[i];
            dx[i] += w[wOffset + static_cast<size_t>(i)] * dyo;
        }
    }
}

template <typename Scalar>
Tensor<Scalar> Linear<Scalar>::Output() const
{
    return this->output;
}

template <typename Scalar>
Tensor<Scalar> Linear<Scalar>::InputGrad() const
{
    return this->inputGrad;
}

// ---------------------------------------------------------------- Conv2d --

template <typename Scalar>
Conv2d<Scalar>::Conv2d(int64_t inChannelsInit, int64_t outChannelsInit, int64_t kernelSizeInit, int64_t strideInit)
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

template <typename Scalar>
void Conv2d<Scalar>::SetWeight(const std::vector<Scalar>& weightInit)
{
    if (static_cast<int64_t>(weightInit.size()) != NumelOf(this->weight.shape))
    {
        throw std::invalid_argument("Conv2d::SetWeight: wrong size");
    }
    this->weight.values = weightInit;
}

template <typename Scalar>
void Conv2d<Scalar>::SetBias(const std::vector<Scalar>& biasInit)
{
    if (static_cast<int64_t>(biasInit.size()) != NumelOf(this->bias.shape))
    {
        throw std::invalid_argument("Conv2d::SetBias: wrong size");
    }
    this->bias.values = biasInit;
}

template <typename Scalar>
std::vector<Scalar> Conv2d<Scalar>::Weight() const
{
    return this->weight.values;
}

template <typename Scalar>
std::vector<Scalar> Conv2d<Scalar>::Bias() const
{
    return this->bias.values;
}

template <typename Scalar>
std::vector<Scalar> Conv2d<Scalar>::WeightGrad() const
{
    return this->weightGrad.values;
}

template <typename Scalar>
std::vector<Scalar> Conv2d<Scalar>::BiasGrad() const
{
    return this->biasGrad.values;
}

template <typename Scalar>
void Conv2d<Scalar>::ZeroGrad()
{
    this->weightGrad.Zero();
    this->biasGrad.Zero();
}

template <typename Scalar>
void Conv2d<Scalar>::Forward(const Tensor<Scalar>& inputInit)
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

    const Scalar* x = this->input.values.data();
    const Scalar* w = this->weight.values.data();
    const Scalar* b = this->bias.values.data();
    Scalar* y = this->output.values.data();
    for (int64_t co = 0; co < this->outChannels; co++)
    {
        for (int64_t i = 0; i < outH; i++)
        {
            for (int64_t j = 0; j < outW; j++)
            {
                Scalar acc = b[co];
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

template <typename Scalar>
void Conv2d<Scalar>::Backward(const Tensor<Scalar>& gradOutput)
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

    const Scalar* dy = gradOutput.values.data();
    const Scalar* x = this->input.values.data();
    const Scalar* w = this->weight.values.data();
    Scalar* dw = this->weightGrad.values.data();
    Scalar* db = this->biasGrad.values.data();
    Scalar* dx = this->inputGrad.values.data();

    for (int64_t co = 0; co < this->outChannels; co++)
    {
        for (int64_t i = 0; i < outH; i++)
        {
            for (int64_t j = 0; j < outW; j++)
            {
                const Scalar g = dy[static_cast<size_t>((co * outH + i) * outW + j)];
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

template <typename Scalar>
Tensor<Scalar> Conv2d<Scalar>::Output() const
{
    return this->output;
}

template <typename Scalar>
Tensor<Scalar> Conv2d<Scalar>::InputGrad() const
{
    return this->inputGrad;
}

// ------------------------------------------------------------- LayerNorm --

template <typename Scalar>
LayerNorm<Scalar>::LayerNorm(double epsInit)
    : eps(epsInit), mean(0.0), rstd(1.0)
{
    if (this->eps < 0.0)
    {
        throw std::invalid_argument("LayerNorm: eps must be non-negative");
    }
}

template <typename Scalar>
void LayerNorm<Scalar>::ZeroGrad()
{
    // No learnable parameters (elementwise_affine=False everywhere in the
    // reference); nothing to reset.
}

template <typename Scalar>
void LayerNorm<Scalar>::Forward(const Tensor<Scalar>& inputInit)
{
    const int64_t n = inputInit.Numel();
    if (n <= 0)
    {
        throw std::invalid_argument("LayerNorm::Forward: empty input");
    }
    this->input = inputInit;
    this->output.Resize(this->input.shape);

    // Double-precision reductions (ATen accumulates mean/var in acc_type).
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++)
    {
        sum += static_cast<double>(this->input.values[static_cast<size_t>(i)]);
    }
    const double meanDouble = sum / static_cast<double>(n);
    double m2 = 0.0;
    for (int64_t i = 0; i < n; i++)
    {
        const double diff = static_cast<double>(this->input.values[static_cast<size_t>(i)]) - meanDouble;
        m2 += diff * diff;
    }
    const double varDouble = m2 / static_cast<double>(n); // biased, like torch

    // ATen stores mean and rstd in scalar_t and applies the affine/normalize
    // step in scalar_t arithmetic, so cache them rounded to Scalar.
    this->mean = meanDouble;
    this->rstd = 1.0 / std::sqrt(varDouble + this->eps);
    const Scalar meanScalar = static_cast<Scalar>(this->mean);
    const Scalar rstdScalar = static_cast<Scalar>(this->rstd);
    Scalar* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        y[i] = (this->input.values[static_cast<size_t>(i)] - meanScalar) * rstdScalar;
    }
}

template <typename Scalar>
void LayerNorm<Scalar>::Backward(const Tensor<Scalar>& gradOutput)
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
    this->inputGrad.Resize(this->input.shape);

    const Scalar* x = this->input.values.data();
    const Scalar* dy = gradOutput.values.data();
    Scalar* dx = this->inputGrad.values.data();
    const Scalar meanScalar = static_cast<Scalar>(this->mean);
    const Scalar rstdScalar = static_cast<Scalar>(this->rstd);

    // Double-precision reductions of dy and dy * xhat.
    double sumDy = 0.0;
    double sumDyXhat = 0.0;
    for (int64_t i = 0; i < n; i++)
    {
        const double xhat = static_cast<double>((x[i] - meanScalar) * rstdScalar);
        const double dyi = static_cast<double>(dy[i]);
        sumDy += dyi;
        sumDyXhat += dyi * xhat;
    }
    const double meanDy = sumDy / static_cast<double>(n);
    const double meanDyXhat = sumDyXhat / static_cast<double>(n);

    // dx_i = rstd * (dy_i - mean(dy) - xhat_i * mean(dy * xhat))
    for (int64_t i = 0; i < n; i++)
    {
        const Scalar xhat = (x[i] - meanScalar) * rstdScalar;
        const double term = static_cast<double>(dy[i]) - meanDy - static_cast<double>(xhat) * meanDyXhat;
        dx[i] = static_cast<Scalar>(term * this->rstd);
    }
}

template <typename Scalar>
Tensor<Scalar> LayerNorm<Scalar>::Output() const
{
    return this->output;
}

template <typename Scalar>
Tensor<Scalar> LayerNorm<Scalar>::InputGrad() const
{
    return this->inputGrad;
}

// ------------------------------------------------------------- LeakyReLU --

template <typename Scalar>
LeakyReLU<Scalar>::LeakyReLU(double negativeSlopeInit)
    : negativeSlope(negativeSlopeInit)
{
}

template <typename Scalar>
void LeakyReLU<Scalar>::ZeroGrad()
{
}

template <typename Scalar>
void LeakyReLU<Scalar>::Forward(const Tensor<Scalar>& inputInit)
{
    this->input = inputInit;
    this->output.Resize(this->input.shape);
    const int64_t n = this->input.Numel();
    const Scalar* x = this->input.values.data();
    Scalar* y = this->output.values.data();
    const Scalar slope = static_cast<Scalar>(this->negativeSlope);
    for (int64_t i = 0; i < n; i++)
    {
        y[i] = x[i] > static_cast<Scalar>(0) ? x[i] : slope * x[i];
    }
}

template <typename Scalar>
void LeakyReLU<Scalar>::Backward(const Tensor<Scalar>& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("LeakyReLU::Backward: grad_output shape does not match output");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.Resize(this->input.shape);
    const Scalar* x = this->input.values.data();
    const Scalar* dy = gradOutput.values.data();
    Scalar* dx = this->inputGrad.values.data();
    const Scalar slope = static_cast<Scalar>(this->negativeSlope);
    for (int64_t i = 0; i < n; i++)
    {
        dx[i] = x[i] > static_cast<Scalar>(0) ? dy[i] : slope * dy[i];
    }
}

template <typename Scalar>
Tensor<Scalar> LeakyReLU<Scalar>::Output() const
{
    return this->output;
}

template <typename Scalar>
Tensor<Scalar> LeakyReLU<Scalar>::InputGrad() const
{
    return this->inputGrad;
}

// -------------------------------------------------------------- Softplus --

template <typename Scalar>
Softplus<Scalar>::Softplus(double betaInit, double thresholdInit)
    : beta(betaInit), threshold(thresholdInit)
{
}

template <typename Scalar>
void Softplus<Scalar>::ZeroGrad()
{
}

template <typename Scalar>
void Softplus<Scalar>::Forward(const Tensor<Scalar>& inputInit)
{
    this->input = inputInit;
    this->output.Resize(this->input.shape);
    const int64_t n = this->input.Numel();
    const Scalar* x = this->input.values.data();
    Scalar* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        const double t = this->beta * static_cast<double>(x[i]);
        if (t > this->threshold)
        {
            y[i] = x[i]; // linear branch, exactly like ATen
        }
        else
        {
            y[i] = static_cast<Scalar>(std::log1p(std::exp(t)) / this->beta);
        }
    }
}

template <typename Scalar>
void Softplus<Scalar>::Backward(const Tensor<Scalar>& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("Softplus::Backward: grad_output shape does not match output");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.Resize(this->input.shape);
    const Scalar* x = this->input.values.data();
    const Scalar* dy = gradOutput.values.data();
    Scalar* dx = this->inputGrad.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        const double t = this->beta * static_cast<double>(x[i]);
        if (t > this->threshold)
        {
            dx[i] = dy[i];
        }
        else
        {
            const double expT = std::exp(t);
            dx[i] = static_cast<Scalar>(static_cast<double>(dy[i]) * expT / (expT + 1.0));
        }
    }
}

template <typename Scalar>
Tensor<Scalar> Softplus<Scalar>::Output() const
{
    return this->output;
}

template <typename Scalar>
Tensor<Scalar> Softplus<Scalar>::InputGrad() const
{
    return this->inputGrad;
}

// ------------------------------------------------------------------ Tanh --

template <typename Scalar>
Tanh<Scalar>::Tanh()
{
}

template <typename Scalar>
void Tanh<Scalar>::ZeroGrad()
{
}

template <typename Scalar>
void Tanh<Scalar>::Forward(const Tensor<Scalar>& inputInit)
{
    this->input = inputInit;
    this->output.Resize(this->input.shape);
    const int64_t n = this->input.Numel();
    const Scalar* x = this->input.values.data();
    Scalar* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        y[i] = std::tanh(x[i]);
    }
}

template <typename Scalar>
void Tanh<Scalar>::Backward(const Tensor<Scalar>& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("Tanh::Backward: grad_output shape does not match output");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.Resize(this->input.shape);
    const Scalar* dy = gradOutput.values.data();
    const Scalar* y = this->output.values.data();
    Scalar* dx = this->inputGrad.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        dx[i] = dy[i] * (static_cast<Scalar>(1) - y[i] * y[i]);
    }
}

template <typename Scalar>
Tensor<Scalar> Tanh<Scalar>::Output() const
{
    return this->output;
}

template <typename Scalar>
Tensor<Scalar> Tanh<Scalar>::InputGrad() const
{
    return this->inputGrad;
}

// --------------------------------------------------------------- Flatten --

template <typename Scalar>
Flatten<Scalar>::Flatten()
{
}

template <typename Scalar>
void Flatten<Scalar>::ZeroGrad()
{
}

template <typename Scalar>
void Flatten<Scalar>::Forward(const Tensor<Scalar>& inputInit)
{
    this->inputShape = inputInit.shape;
    this->output.Resize({inputInit.Numel()});
    this->output.values = inputInit.values;
}

template <typename Scalar>
void Flatten<Scalar>::Backward(const Tensor<Scalar>& gradOutput)
{
    if (gradOutput.shape.size() != 1 || gradOutput.Numel() != NumelOf(this->inputShape))
    {
        throw std::invalid_argument("Flatten::Backward: grad_output must be 1-D of the input numel");
    }
    this->inputGrad.Resize(this->inputShape);
    this->inputGrad.values = gradOutput.values;
}

template <typename Scalar>
Tensor<Scalar> Flatten<Scalar>::Output() const
{
    return this->output;
}

template <typename Scalar>
Tensor<Scalar> Flatten<Scalar>::InputGrad() const
{
    return this->inputGrad;
}

// ------------------------------------------------- explicit instantiations --

template class Tensor<float>;
template class Tensor<double>;
template class Linear<float>;
template class Linear<double>;
template class Conv2d<float>;
template class Conv2d<double>;
template class LayerNorm<float>;
template class LayerNorm<double>;
template class LeakyReLU<float>;
template class LeakyReLU<double>;
template class Softplus<float>;
template class Softplus<double>;
template class Tanh<float>;
template class Tanh<double>;
template class Flatten<float>;
template class Flatten<double>;

} // namespace streamx
