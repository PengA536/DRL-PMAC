"""
evaluate.py
~~~~~~~~~~~~

Script for evaluating a trained TD3 agent on the PMSM control task.
The evaluation runs one or more episodes without exploration noise and
computes a set of performance metrics for each episode.  The results
are printed to the console and averaged across episodes.  See
``utils.py`` for a description of the metrics.
"""

from __future__ import annotations

import argparse
import os
from typing import Optional, Dict, List

import numpy as np

from .environment import MotorEnv
from .td3 import TD3Agent
from .utils import evaluate_metrics


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained TD3 agent on the PMSM environment.")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the saved model file.')
    parser.add_argument('--episodes', type=int, default=5, help='Number of evaluation episodes.')
    parser.add_argument('--max_steps', type=int, default=2000, help='Maximum steps per episode.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
    return parser.parse_args(args)


def run_episode(env: MotorEnv, agent: TD3Agent, max_steps: int) -> Dict[str, List[float]]:
    """Run a single evaluation episode and collect trajectory data."""
    state = env.reset()
    traj = {'omega': [], 'i_d': [], 'i_q': []}
    for t in range(max_steps):
        action = agent.select_action(state, noise_std=0.0)
        next_state, reward, done, info = env.step(action)
        omega_m, i_d, i_q = state
        traj['omega'].append(omega_m)
        traj['i_d'].append(i_d)
        traj['i_q'].append(i_q)
        state = next_state
        if done:
            break
    return traj


def main() -> None:
    args = parse_args()

    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)

    env = MotorEnv(seed=args.seed)
    agent = TD3Agent(state_dim=env.state_dim, action_dim=env.action_dim, max_action=env.max_voltage)
    agent.load(args.model_path)

    all_metrics: Dict[str, List[float]] = {}
    for ep in range(args.episodes):
        traj = run_episode(env, agent, args.max_steps)
        metrics = evaluate_metrics(traj, env.omega_ref, env.dt)
        for k, v in metrics.items():
            all_metrics.setdefault(k, []).append(v)
        print(f"Episode {ep+1}/{args.episodes}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    print("\nAverage metrics over", args.episodes, "episodes:")
    for k, values in all_metrics.items():
        mean_val = float(np.mean(values))
        std_val = float(np.std(values))
        print(f"  {k}: {mean_val:.4f} ± {std_val:.4f}")


if __name__ == '__main__':
    main()