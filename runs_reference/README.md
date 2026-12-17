# StreamX reference runs

Each task was run for 100,000 environment steps with the StreamX C++ implementation and the original Python implementation in `streaming-drl/`. All runs used seed 0, FP32 model parameters, and CPU execution. The experiment uses the dense observation variants with the upstream network widths, sparse initialization targets, and training settings.

## Run settings

| Algorithm | Task | Action space | Upstream Python | Hidden width | Learning rate | Entropy coefficient | CPU allocation per run |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| Stream-Q | CartPole-v1 | Discrete | `stream_q.py` | 128 | 0.0003 | | 1 core, 1 thread (pinned to CPU 0) |
| Stream-SARSA | CartPole-v1 | Discrete | `stream_sarsa.py` | 128 | 0.0003 | | 1 core, 1 thread (pinned to CPU 2) |
| Stream-AC | CartPole-v1 | Discrete | `stream_ac_discrete.py` | 128 | Actor 0.0001, critic 0.0003 | 0.2 | 1 core, 1 thread (pinned to CPU 4) |
| Stream-AC | HalfCheetah-v4 | Continuous | `stream_ac_continuous.py` | 128 | Actor 0.0001, critic 0.0002 | 0.01 | 1 core, 1 thread (pinned to CPU 0) |
| Stream-RAC | HalfCheetah-v4 | Continuous | `stream_rac_continuous.py` | 256 | Actor 0.0001, critic 0.0003 | 0.025 | 1 core, 1 thread (pinned to CPU 2) |
| Stream-TD | CartPole-v1 | Discrete | `stream_td.py` | 128 | 0.0003 | | 1 core, 1 thread (pinned to CPU 4) |
| Stream-TD | HalfCheetah-v4 | Continuous | `stream_td.py` | 128 | 0.0003 | | 1 core, 1 thread (pinned to CPU 6) |

- Common settings are discount factor `gamma=0.99`, trace decay `lambda=0.8`, optimizer `beta=0.99995`, and target initialization sparsity `0.95`. Stream-Q and Stream-SARSA decay epsilon linearly from 1.0 to 0.01 over the first 20% of the 100,000-step budget, using the agent's action-sampling counter.
- CartPole uses the upstream 1,000-step episode limit. HalfCheetah also uses a 1,000-step limit. All runs flatten observations, record episode statistics, and normalize observations and scale training rewards online. Continuous Stream-AC uses the upstream action clipping wrapper.
- Stream-TD predicts the value of the upstream uniformly sampled behavior policy. Both backends explicitly seed the action space to 0 to share the trajectory. C++ Stream-AC, Stream-RAC, and Stream-TD use the Python reference initialization, Torch random number generation where applicable, and upstream preprocessing. Native C++ Stream-Q and Stream-SARSA use the same seed with their own random number generation, initialization, and preprocessing.
- Machine and runtime were Intel Core i5-12450H (x86-64), Python 3.11.14, PyTorch 2.3.0, Gymnasium 0.29.1, MuJoCo 2.3.7, and NumPy 1.26.4. Each run was pinned to one logical CPU, with one compute thread. For each task, Python and C++ ran sequentially on the same logical CPU. Up to four task pairs ran concurrently on distinct physical cores. OpenMP, MKL, and OpenBLAS were limited to one thread per process. Throughput reflects these conditions.

## Files and metrics

- Each algorithm folder contains `learning_curves.png` and `learning_curves.pdf`, `metrics.csv` with one row per task and backend, and an `episodes_<domain>_<backend>.csv` per run. The episode CSV records the ending environment step, unscaled episodic return, and episode length. It includes completed episodes within the budget. The figures show raw episode values and the trailing 50-episode curves.
- Stream-TD plots online prediction RMSE. For each state, the value is recorded before the update and compared with the realized discounted sum of scaled rewards through the end of that episode, including the reward on the current transition. The evaluation return ends at truncation, while the agent uses the upstream bootstrap rule. The episode logs provide squared-error sums and sample counts. Summary and trailing RMSEs pool squared errors across samples before taking the square root. Episodic returns are also available for the random behavior policy.
- `metrics.csv` includes the mean and final-100 mean episodic return. For TD it also includes pooled prediction RMSE over all completed episodes and over the final 100 episodes. Final-100 statistics use all completed episodes if there are fewer than 100. The parameter digest hashes the final FP32 parameters in binding order. The episode and digest match columns compare the two backends on the same task.
- `loop_seconds` and `loop_steps_per_second` cover environment stepping, policy and learner calls, preprocessing, episode CSV writes, and TD prediction evaluation when applicable. Process wall time, user and system CPU time, and peak resident memory are measured with GNU time. Peak RSS is in MiB and covers the full process, including loaded libraries.
