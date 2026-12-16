#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <cmath>
#include "Version.h"
#include "StreamXLayers.h"
#include "StreamingOptimizer.h"
#include "SparseInit.h"
#include "ObsRewardTransforms.h"
#include "StreamQ.h"

namespace py = pybind11;
using namespace streamx;

// All bindings are float64 (double): the core runs in double precision
// project-wide (see StreamXLayers.h).

namespace
{
// Gymnasium CartPole-v1's default Euler integrator. Keep the hidden
// state in double and round only the observations returned to the agent.
bool StepCartPole(std::array<double, 4>& state, int64_t action)
{
    auto [x, xDot, theta, thetaDot] = state;
    constexpr double tau = 0.02;
    constexpr double mass = 1.1;
    constexpr double poleMass = 0.1;
    constexpr double halfLength = 0.5;
    constexpr double poleMassLength = poleMass * halfLength;
    constexpr double thetaLimit = 12.0 * 2.0 * 3.14159265358979323846 / 360.0;
    const double force = action == 1 ? 10.0 : -10.0;
    const double cosTheta = std::cos(theta);
    const double sinTheta = std::sin(theta);
    // NumPy's scalar power calls libm. Keep pow rather than folding it to
    // multiplication, which can round differently.
    static const volatile double square = 2.0;
    const double temp = (force + poleMassLength * std::pow(thetaDot, square) * sinTheta) / mass;
    const double thetaAcc = (9.8 * sinTheta - cosTheta * temp)
        / (halfLength * (4.0 / 3.0 - poleMass * std::pow(cosTheta, square) / mass));
    const double xAcc = temp - poleMassLength * thetaAcc * cosTheta / mass;
    state = {x + tau * xDot, xDot + tau * xAcc, theta + tau * thetaDot, thetaDot + tau * thetaAcc};
    return state[0] < -2.4 || state[0] > 2.4 || state[2] < -thetaLimit || state[2] > thetaLimit;
}

std::pair<int64_t, bool> RunCartPoleEpisode(StreamQ& agent, NormalizeObservation& normalizer,
                                            ScaleReward& scaler, std::array<double, 4> state,
                                            int64_t remainingSteps)
{
    Tensor raw({4});
    auto normalize = [&]
    {
        for (size_t i = 0; i < state.size(); ++i)
        {
            raw.values[i] = static_cast<float>(state[i]);
        }
        return normalizer.Normalize(raw);
    };
    Tensor obs = normalize();
    int64_t action = agent.SampleAction(obs).first;
    for (int64_t t = 1; t <= remainingSteps; ++t)
    {
        const bool terminated = StepCartPole(state, action);
        const bool truncated = t == 1000;
        const bool done = terminated || truncated;
        Tensor nextObs = normalize();
        const double reward = scaler.Scale(1.0, terminated, truncated);
        const auto [nextAction, nongreedy] = done ? std::pair<int64_t, bool>{-1, false}
                                                  : agent.SampleAction(nextObs);
        agent.UpdateParams(obs, action, reward, nextObs, terminated, truncated, nongreedy);
        if (done)
        {
            return {t, true};
        }
        obs = std::move(nextObs);
        action = nextAction;
    }
    return {remainingSteps, false};
}

void BindTensor(py::module_& m, const char* name)
{
    py::class_<Tensor>(m, name)
        .def(py::init<std::vector<int64_t>>(), "Create a zero-filled tensor", py::arg("shape"))
        .def(py::init<std::vector<double>, std::vector<int64_t>>(), "Create a tensor from values and a shape",
             py::arg("values"), py::arg("shape"))
        .def_readwrite("values", &Tensor::values)
        .def_readwrite("shape", &Tensor::shape)
        .def("numel", &Tensor::Numel, "Total number of elements")
        .def("zero", &Tensor::Zero, "Fill values with zeros, keeping the shape")
        .def("resize", &Tensor::Resize, "Set the shape and fill with zeros", py::arg("shape"));
}

void BindLinear(py::module_& m, const char* name)
{
    py::class_<Linear>(m, name)
        .def(py::init<int64_t, int64_t>(), "y = x W^T + b, like torch.nn.Linear",
             py::arg("in_features"), py::arg("out_features"))
        .def("set_weight", &Linear::SetWeight, "Set weights, row-major {out, in}", py::arg("weight"))
        .def("set_bias", &Linear::SetBias, "Set biases", py::arg("bias"))
        .def("weight", &Linear::Weight, "Get weights as a flat row-major list")
        .def("bias", &Linear::Bias, "Get biases")
        .def("weight_grad", &Linear::WeightGrad, "Get accumulated weight gradients")
        .def("bias_grad", &Linear::BiasGrad, "Get accumulated bias gradients")
        .def("zero_grad", &Linear::ZeroGrad, "Reset parameter gradients (like optimizer.zero_grad())")
        .def("forward", &Linear::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Linear::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Linear::Output, "The output tensor of the last forward")
        .def("input_grad", &Linear::InputGrad, "The input gradient of the last backward")
        .def("weight_shape", &Linear::WeightShape, "Shape of the weight tensor, {out, in}");
}

void BindConv2d(py::module_& m, const char* name)
{
    py::class_<Conv2d>(m, name)
        .def(py::init<int64_t, int64_t, int64_t, int64_t>(),
             "Cross-correlation conv, square kernel, no padding, no dilation (torch.nn.Conv2d)",
             py::arg("in_channels"), py::arg("out_channels"), py::arg("kernel_size"), py::arg("stride"))
        .def("set_weight", &Conv2d::SetWeight, "Set weights, row-major {out_c, in_c, k, k}", py::arg("weight"))
        .def("set_bias", &Conv2d::SetBias, "Set biases", py::arg("bias"))
        .def("weight", &Conv2d::Weight, "Get weights as a flat row-major list")
        .def("bias", &Conv2d::Bias, "Get biases")
        .def("weight_grad", &Conv2d::WeightGrad, "Get accumulated weight gradients")
        .def("bias_grad", &Conv2d::BiasGrad, "Get accumulated bias gradients")
        .def("zero_grad", &Conv2d::ZeroGrad, "Reset parameter gradients")
        .def("forward", &Conv2d::Forward, "Run the layer on a {C, H, W} tensor", py::arg("input"))
        .def("backward", &Conv2d::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Conv2d::Output, "The output tensor of the last forward")
        .def("input_grad", &Conv2d::InputGrad, "The input gradient of the last backward")
        .def("weight_shape", &Conv2d::WeightShape, "Shape of the weight tensor, {out_c, in_c, k, k}");
}

void BindLayerNorm(py::module_& m, const char* name)
{
    py::class_<LayerNorm>(m, name)
        .def(py::init<double>(), "Whole-tensor layer normalization (elementwise_affine=False)",
             py::arg("eps") = 1e-5)
        .def("zero_grad", &LayerNorm::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &LayerNorm::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &LayerNorm::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &LayerNorm::Output, "The output tensor of the last forward")
        .def("input_grad", &LayerNorm::InputGrad, "The input gradient of the last backward");
}

void BindLeakyReLU(py::module_& m, const char* name)
{
    py::class_<LeakyReLU>(m, name)
        .def(py::init<double>(), "LeakyReLU activation", py::arg("negative_slope") = 0.01)
        .def("zero_grad", &LeakyReLU::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &LeakyReLU::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &LeakyReLU::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &LeakyReLU::Output, "The output tensor of the last forward")
        .def("input_grad", &LeakyReLU::InputGrad, "The input gradient of the last backward");
}

void BindSoftplus(py::module_& m, const char* name)
{
    py::class_<Softplus>(m, name)
        .def(py::init<double, double>(), "Softplus activation (torch.nn.Softplus)",
             py::arg("beta") = 1.0, py::arg("threshold") = 20.0)
        .def("zero_grad", &Softplus::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Softplus::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Softplus::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Softplus::Output, "The output tensor of the last forward")
        .def("input_grad", &Softplus::InputGrad, "The input gradient of the last backward");
}

void BindTanh(py::module_& m, const char* name)
{
    py::class_<Tanh>(m, name)
        .def(py::init<>(), "Elementwise tanh")
        .def("zero_grad", &Tanh::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Tanh::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Tanh::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Tanh::Output, "The output tensor of the last forward")
        .def("input_grad", &Tanh::InputGrad, "The input gradient of the last backward");
}

void BindFlatten(py::module_& m, const char* name)
{
    py::class_<Flatten>(m, name)
        .def(py::init<>(), "Collapse every dimension into one (torch.nn.Flatten(start_dim=0))")
        .def("zero_grad", &Flatten::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Flatten::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Flatten::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Flatten::Output, "The output tensor of the last forward")
        .def("input_grad", &Flatten::InputGrad, "The input gradient of the last backward");
}

void BindStreamingOptimizer(py::module_& m, const char* name)
{
    py::class_<StreamingOptimizer>(m, name)
        .def(py::init<double, double, double, double, double>(),
             "Streaming optimizer with eligibility traces and a running-max update bound "
             "(optimizer.py StreamingOptimizer). Registered layers must outlive the optimizer.",
             py::arg("lr") = 1e-4, py::arg("gamma") = 0.99, py::arg("lamda") = 0.8,
             py::arg("beta") = 0.99995, py::arg("eps") = 1e-8)
        .def("add_layer", static_cast<void (StreamingOptimizer::*)(Linear*)>(&StreamingOptimizer::AddLayer),
             "Register a Linear layer's weight and bias parameters (in that order)", py::arg("layer"))
        .def("add_layer", static_cast<void (StreamingOptimizer::*)(Conv2d*)>(&StreamingOptimizer::AddLayer),
             "Register a Conv2d layer's weight and bias parameters (in that order)", py::arg("layer"))
        .def("zero_grad", &StreamingOptimizer::ZeroGrad, "Zero every registered parameter gradient")
        .def("step", &StreamingOptimizer::Step,
             "One optimizer step; reset=True zeroes the eligibility traces after the update",
             py::arg("delta") = 1.0, py::arg("reset") = false)
        .def("set_grad", &StreamingOptimizer::SetGrad,
             "Overwrite the gradient of registered parameter `index` (like p.grad = ...)",
             py::arg("index"), py::arg("values"))
        .def("param", &StreamingOptimizer::Param, "Copy of registered parameter `index` values", py::arg("index"))
        .def("trace", &StreamingOptimizer::Trace,
             "Copy of the eligibility trace of registered parameter `index`", py::arg("index"))
        .def("max_v", &StreamingOptimizer::MaxV,
             "Copy of the running max of registered parameter `index`", py::arg("index"))
        .def("num_params", &StreamingOptimizer::NumParams, "Number of registered parameter tensors");
}

void BindBoundedOptimizer(py::module_& m, const char* name)
{
    py::class_<BoundedOptimizer>(m, name)
        .def(py::init<double, double, double, double>(),
             "Adam-like optimizer with a running-max second moment (optimizer.py BoundedOptimizer; "
             "unused by the reference experiment scripts, ported for completeness). "
             "Registered layers must outlive the optimizer.",
             py::arg("lr") = 1e-4, py::arg("beta1") = 0.9, py::arg("beta2") = 0.999, py::arg("eps") = 1e-8)
        .def("add_layer", static_cast<void (BoundedOptimizer::*)(Linear*)>(&BoundedOptimizer::AddLayer),
             "Register a Linear layer's weight and bias parameters (in that order)", py::arg("layer"))
        .def("add_layer", static_cast<void (BoundedOptimizer::*)(Conv2d*)>(&BoundedOptimizer::AddLayer),
             "Register a Conv2d layer's weight and bias parameters (in that order)", py::arg("layer"))
        .def("zero_grad", &BoundedOptimizer::ZeroGrad, "Zero every registered parameter gradient")
        .def("step", &BoundedOptimizer::Step, "One optimizer step")
        .def("set_grad", &BoundedOptimizer::SetGrad,
             "Overwrite the gradient of registered parameter `index` (like p.grad = ...)",
             py::arg("index"), py::arg("values"))
        .def("param", &BoundedOptimizer::Param, "Copy of registered parameter `index` values", py::arg("index"))
        .def("exp_avg", &BoundedOptimizer::ExpAvg,
             "Copy of the exp_avg state of registered parameter `index`", py::arg("index"))
        .def("max_v", &BoundedOptimizer::MaxV,
             "Copy of the running max of registered parameter `index`", py::arg("index"))
        .def("step_count", &BoundedOptimizer::StepCount,
             "Number of steps taken for registered parameter `index`", py::arg("index"))
        .def("num_params", &BoundedOptimizer::NumParams, "Number of registered parameter tensors");
}
} // namespace

PYBIND11_MODULE(streamx_core, m)
{
    m.doc() = "C++ core of the Stream-X streaming deep reinforcement learning algorithms"; // Module docstring

    m.def("core_version", &streamx::core_version,
          "Version of the streamx C++ core");

    // ---- Layers (Stage 3, float64) ----
    BindTensor(m, "Tensor");
    BindLinear(m, "Linear");
    BindConv2d(m, "Conv2d");
    BindLayerNorm(m, "LayerNorm");
    BindLeakyReLU(m, "LeakyReLU");
    BindSoftplus(m, "Softplus");
    BindTanh(m, "Tanh");
    BindFlatten(m, "Flatten");

    // ---- Optimizers (Stage 4) ----
    BindStreamingOptimizer(m, "StreamingOptimizer");
    BindBoundedOptimizer(m, "BoundedOptimizer");

    // ---- Sparse init (Stage 5) ----
    m.def("sparse_init", &streamx::SparseInit,
          "ERK global-sparsity initialization (sparse_init.py): re-initializes every weight row and "
          "zeroes ceil(sparsity * row_width) random positions per row; biases are zeroed. Returns the "
          "per-layer sparsity ordered [linears..., convs...]. `seed` omitted = random.",
          py::arg("linears"), py::arg("convs"), py::arg("target_sparsity"),
          py::arg("init_type") = "uniform", py::arg("seed") = std::nullopt,
          py::arg("min_density") = 0.0, py::arg("max_density") = 1.0, py::arg("min_active") = 0);

    // ---- Observation / reward transforms (Stage 6) ----
    py::class_<SampleMeanStd>(m, "SampleMeanStd")
        .def(py::init<std::vector<int64_t>>(), "Welford-style running mean and sample variance per element",
             py::arg("shape") = std::vector<int64_t>{})
        .def("update", &SampleMeanStd::Update, "Update the running statistics with a sample", py::arg("x"))
        .def("mean", &SampleMeanStd::Mean, "Current running mean")
        .def("var", &SampleMeanStd::Var, "Current running sample variance")
        .def("count", &SampleMeanStd::Count, "Number of updates so far");

    py::class_<NormalizeObservation>(m, "NormalizeObservation")
        .def(py::init<std::vector<int64_t>, double, int64_t>(),
             "Running observation normalization (obs_reward_transforms.py). shared_axis=-1 normalizes "
             "per element; shared_axis=a keeps per-frame stats excluding the stack axis a (Atari frame "
             "stacks). Apply any transform to the observation before calling normalize.",
             py::arg("obs_shape"), py::arg("epsilon") = 1e-8, py::arg("shared_axis") = -1)
        .def("normalize", &NormalizeObservation::Normalize,
             "Update the stats and return the normalized observation", py::arg("obs"))
        .def("mean", &NormalizeObservation::Mean, "Current observation mean")
        .def("var", &NormalizeObservation::Var, "Current observation variance")
        .def("count", &NormalizeObservation::Count, "Number of updates so far")
        .def("epsilon", &NormalizeObservation::Epsilon, "The epsilon used in the normalization");

    py::class_<ScaleReward>(m, "ScaleReward")
        .def(py::init<double, double>(),
             "Discounted-return-trace reward scaling (obs_reward_transforms.py ScaleReward)",
             py::arg("gamma") = 0.99, py::arg("epsilon") = 1e-8)
        .def("scale", &ScaleReward::Scale,
             "Scale a reward; resets the trace on terminated/truncated (after scaling)",
             py::arg("reward"), py::arg("terminated") = false, py::arg("truncated") = false)
        .def("reward_trace", &ScaleReward::RewardTrace, "Current discounted return trace")
        .def("var", &ScaleReward::Var, "Current return-trace variance")
        .def("mean", &ScaleReward::Mean, "Current return-trace mean")
        .def("count", &ScaleReward::Count, "Number of updates so far");

    m.def("_run_cartpole_episode", &RunCartPoleEpisode);

    // ---- Stream-Q agent (Stage 7) ----
    py::class_<StreamQ>(m, "StreamQ")
        .def(py::init<int64_t, int64_t, int64_t, double, double, double, double,
                      double, double, double, int64_t, double, std::optional<uint64_t>>(),
             "Stream-Q agent (stream_q.py dense variant): sparse-initialized MLP tower, "
             "StreamingOptimizer, linear epsilon schedule with the non-greedy trace-reset rule. "
             "seed omitted = random.",
             py::arg("n_obs"), py::arg("n_actions"), py::arg("hidden_size") = 128,
             py::arg("lr") = 3e-4, py::arg("gamma") = 0.99, py::arg("lamda") = 0.8,
             py::arg("beta") = 0.99995, py::arg("epsilon_target") = 0.01,
             py::arg("epsilon_start") = 1.0, py::arg("exploration_fraction") = 0.2,
             py::arg("total_steps") = 500000, py::arg("target_sparsity") = 0.95,
             py::arg("seed") = std::nullopt)
        .def("q", &StreamQ::Q, "Action values for a state", py::arg("s"))
        .def("sample_action", &StreamQ::SampleAction,
             "Epsilon-greedy action; returns (action, is_nongreedy)", py::arg("s"))
        .def("update_params", &StreamQ::UpdateParams,
             "One learning step; returns delta",
             py::arg("s"), py::arg("a"), py::arg("r"), py::arg("s_prime"),
             py::arg("terminated"), py::arg("truncated"), py::arg("is_nongreedy"))
        .def("epsilon", &StreamQ::Epsilon, "Current epsilon")
        .def("time_step", &StreamQ::TimeStep, "Number of sample_action calls so far")
        .def("n_actions", &StreamQ::NActions, "Number of actions")
        .def("flat_params", &StreamQ::FlatParams,
             "Flat parameter snapshot [lin1.w, lin1.b, lin2.w, lin2.b, head.w, head.b]")
        .def("set_flat_params", &StreamQ::SetFlatParams,
             "Overwrite all parameters from a flat snapshot", py::arg("values"));
}
