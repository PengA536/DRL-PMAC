"""
train.py
~~~~~~~~

Script for training the TD3 agent on the permanent magnet synchronous
motor environment.  The training loop interacts with the environment
to collect experience, obtains demonstration samples from an MPC
controller, stores both in replay buffers and performs gradient
updates according to the TD3 algorithm.  Hyperparameters can be
configured via command line flags.

Examples
--------
To train the agent for 10 episodes of 2000 steps each and save the
resulting models to disk:

```
python train.py --episodes 10 --max_steps 2000 --save_path td3_motor.pt
```

See the README for a more detailed description of the training
procedure.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import numpy as np

from .environment import MotorEnv
from .mpc import MPCController
from .replay_buffer import ReplayBuffer, DemonstrationBuffer
from .td3 import TD3Agent


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a TD3 agent for PMSM control.")
    parser.add_argument('--episodes', type=int, default=50, help='Number of training episodes.')
    parser.add_argument('--max_steps', type=int, default=2000, help='Maximum steps per episode.')
    parser.add_argument('--start_timesteps', type=int, default=1000, help='Number of initial steps without training.')
    parser.add_argument('--batch_size', type=int, default=64, help='Mini‐batch size for training.')
    parser.add_argument('--buffer_size', type=int, default=100000, help='Capacity of the replay buffers.')
    parser.add_argument('--lambda_decay_steps', type=int, default=50000, help='Decay schedule for demonstration sampling.')
    parser.add_argument('--exploration_noise', type=float, default=0.1, help='Std dev of exploration noise.')
    parser.add_argument('--save_path', type=str, default='td3_motor.pt', help='File path to save the trained model.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility.')
    return parser.parse_args(args)


def main() -> None:
    args = parse_args()

    # Set seeds for reproducibility
    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)

    env = MotorEnv(seed=args.seed)
    mpc_controller = MPCController(env)
    # Replay buffers
    replay_buffer = ReplayBuffer(args.buffer_size)
    demo_buffer = DemonstrationBuffer(args.buffer_size)

    # Agent
    agent = TD3Agent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        max_action=env.max_voltage,
    )

    total_steps = 0
    for episode in range(args.episodes):
        state = env.reset()
        episode_reward = 0.0
        for t in range(args.max_steps):
            # Select action with exploration noise
            if total_steps < args.start_timesteps:
                action = np.random.uniform(-env.max_voltage, env.max_voltage, size=env.action_dim)
            else:
                action = agent.select_action(state, noise_std=args.exploration_noise)

            # Step the environment
            next_state, reward, done, info = env.step(action)
            episode_reward += reward
            # Store in replay buffer
            replay_buffer.add(state, action, reward, next_state, done)
            # Generate demonstration from MPC
            mpc_action = mpc_controller.mpc_action(state)
            demo_next_state = env.simulate_next_state(state, mpc_action)
            demo_reward = env._compute_reward(state, mpc_action)
            demo_buffer.add(state, mpc_action, demo_reward, demo_next_state, done)

            state = next_state
            total_steps += 1

            # Compute demonstration sampling weight lambda(t)
            if args.lambda_decay_steps > 0:
                lambda_sample = max(1.0 - total_steps / args.lambda_decay_steps, 0.0)
            else:
                lambda_sample = 0.0
            # Train agent after collecting sufficient experience
            if total_steps >= args.start_timesteps:
                agent.train(replay_buffer, demo_buffer, args.batch_size, lambda_sample, iterations=1)

            if done:
                break

        print(f"Episode {episode+1}/{args.episodes}: reward={episode_reward:.2f}")

    # Save the trained model
    if args.save_path:
        directory = os.path.dirname(args.save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        agent.save(args.save_path)
        print(f"Model saved to {args.save_path}")


if __name__ == '__main__':
    main()