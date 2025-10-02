# PMSM Adaptive Control via MPC‐Guided TD3

This repository contains a reproducible reference implementation of the
research project described in the supplied LaTeX document.  The goal
is to optimise the adaptive control of a permanent magnet synchronous
motor (PMSM) using a hybrid approach that combines a model predictive
controller (MPC) with deep reinforcement learning (TD3).  The
implemented environment, algorithms and experiment scripts enable
other researchers to replicate the published results, experiment with
alternative configurations and extend the work to new applications.

## Overview

High‐performance motion control systems, such as those found in
machine tools and robotics, demand precise speed tracking, low
overshoot and minimal energy consumption.  Traditional PID and
model‐based controllers struggle when faced with nonlinear coupling
and parameter uncertainties.  Deep reinforcement learning (RL) can
learn complex control policies directly from data, but pure RL often
suffers from data inefficiency and unstable training.  To address
these challenges the project implements the following components:

1. **Motor dynamics simulation:**  A continuous‐time model of a
   three‐phase PMSM is discretised with a small time step.  The
   environment exposes the angular velocity and d/q axis currents as
   the state and accepts d/q axis voltages as actions.  Random load
   torques model external disturbances.
2. **Model predictive controller (MPC):**  To provide high quality
   short‐term actions, the nonlinear dynamics are linearised around
   the current operating point and an infinite‐horizon linear
   quadratic regulator (LQR) is solved.  The resulting control is
   used both as a strong baseline and as demonstration data for
   bootstrapping the RL agent.
3. **TD3 agent:**  The RL agent implements the Twin Delayed Deep
   Deterministic policy gradient algorithm.  Two critic networks
   evaluate the state–action value function and a deterministic
   policy network outputs voltage commands.  Clipped double Q‐learning,
   delayed policy updates and target policy smoothing improve
   stability.  A time–varying mixture coefficient determines
   whether gradient updates sample from the agent’s own replay buffer
   or from the MPC demonstration buffer.
4. **Training and evaluation scripts:**  Command line tools train the
   RL agent from scratch, periodically integrate MPC demonstrations
   and save the learned model.  A separate script loads a trained
   model and computes common control performance metrics.

All code is written in Python with minimal dependencies to ease
installation and cross‐platform use.

## Repository Structure

```
motor_control_project/
├── environment.py      # PMSM environment simulation
├── mpc.py              # Linearisation and LQR controller implementation
├── replay_buffer.py    # Experience replay buffers for RL and demonstrations
├── td3.py              # Actor, critic and TD3 agent definitions
├── train.py            # Training script
├── evaluate.py         # Evaluation script
├── utils.py            # Metric computation functions
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation (this file)
```

The repository is self–contained and does not rely on any external
datasets.  All simulations generate synthetic data on the fly.

## Installation

1. **Clone the repository:**

   ```bash
   git clone <repository_url>
   cd motor_control_project
   ```

2. **Create a virtual environment (optional but recommended):**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

The project depends on NumPy, SciPy, PyTorch and related libraries.
All dependencies are common open source packages available on the
Python Package Index (PyPI).

## Running the Experiments

### Training

To train the TD3 agent with MPC demonstrations run:

```bash
python train.py --episodes 50 --max_steps 2000 --save_path models/td3_motor.pt
```

Key command line options:

| Option                  | Description                                               | Default |
|-------------------------|-----------------------------------------------------------|---------|
| `--episodes`            | Number of training episodes                               | `50`    |
| `--max_steps`           | Maximum steps per episode                                | `2000`  |
| `--start_timesteps`     | Steps of random exploration before training begins       | `1000`  |
| `--batch_size`          | Mini–batch size for gradient updates                     | `64`    |
| `--buffer_size`         | Capacity of the replay buffers                           | `100000`|
| `--lambda_decay_steps`  | Number of steps over which MPC sampling probability decays | `50000`|
| `--exploration_noise`   | Standard deviation of Gaussian exploration noise         | `0.1`   |
| `--save_path`           | Where to store the trained model (directory created as needed) | `td3_motor.pt` |

Training progress is printed after each episode.  At the end of the
run the actor and critic parameters are saved to the specified file.

### Evaluation

After training, evaluate the learned policy by running:

```bash
python evaluate.py --model_path models/td3_motor.pt --episodes 5
```

This script loads the saved model, runs the environment without
exploration noise and reports the following metrics averaged across
episodes:

- **RMSE:** Root mean square error of the rotor speed relative to the reference.
- **Overshoot (%):** Percentage overshoot beyond the desired speed.
- **SettlingTime (s):** Time required for the speed to remain within 2 % of the reference.
- **Energy:** Integral of squared currents (approximating copper losses).
- **Sigma_v:** Standard deviation of the speed trajectory.

These metrics allow a quantitative comparison against baseline
controllers and reproduce the performance tables discussed in the
source document.

## Troubleshooting

* The agent fails to learn or rewards remain low: try reducing the
  exploration noise or increasing the training duration.  Ensuring
  that the replay buffers contain sufficient samples before training
  begins is crucial for stable learning.
* Training diverges or produces NaNs: verify that your Python
  environment uses versions of PyTorch and SciPy compatible with the
  code.  Updating to the latest stable releases often resolves
  numerical issues.
* Evaluation metrics are worse than expected: adjust the LQR weight
  matrices in `mpc.py` or the reward weights `alpha`, `beta` and
  `gamma` in `environment.py` to rebalance the trade–offs between
  tracking accuracy and energy consumption.

## Extending the Project

The modular structure of the repository makes it easy to extend or
modify the experiments:

* **Alternative reinforcement learning algorithms:**  Implement
  additional agents (e.g. SAC, PPO) by following the pattern in
  `td3.py`.  Swap the agent class in `train.py` to compare methods.
* **Modified dynamics:**  The `MotorEnv` class factors out all
  parameters; adjust inductance, resistance or friction to model
  different motors or to test robustness against parameter
  uncertainty.
* **Reward shaping:**  Tune the coefficients `alpha`, `beta` and
  `gamma` in `MotorEnv` to emphasise different objectives, or
  implement state–dependent rewards for richer behaviour.
* **Real hardware integration:**  Replace the simulation in
  `environment.py` with calls to a hardware API to deploy the learned
  policy on an actual motor.  Ensure that voltage commands are
  properly scaled and safety limits enforced.

We welcome contributions and issue reports via the project’s GitHub
page.