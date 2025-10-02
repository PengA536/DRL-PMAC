"""
td3.py
~~~~~~

Implementation of the Twin Delayed Deep Deterministic policy gradient
(TD3) algorithm.  TD3 improves upon the deterministic policy gradient
(DDPG) by incorporating three key modifications: clipped double Q
learning, delayed policy updates and target policy smoothing.  In
addition, this implementation supports sampling demonstration
transitions from a separate buffer with a time‐varying probability.

References:
  - Fujimoto, H., van Hoof, H., & Meger, D. (2018). Addressing
    function approximation error in actor‐critic methods.  arXiv
    preprint arXiv:1802.09477.
"""

from __future__ import annotations

import random
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .replay_buffer import ReplayBuffer, DemonstrationBuffer


class Actor(nn.Module):
    """Deterministic policy network mapping states to continuous actions."""

    def __init__(self, state_dim: int, action_dim: int, max_action: float) -> None:
        super().__init__()
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)
        self.max_action = max_action
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        a = torch.relu(self.l1(state))
        a = torch.relu(self.l2(a))
        a = torch.tanh(self.l3(a))
        return a * self.max_action


class Critic(nn.Module):
    """Twin critic networks estimating the state–action value."""

    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        # Q1 architecture
        self.l1 = nn.Linear(state_dim + action_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 1)
        # Q2 architecture
        self.l4 = nn.Linear(state_dim + action_dim, 256)
        self.l5 = nn.Linear(256, 256)
        self.l6 = nn.Linear(256, 1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([state, action], dim=1)
        q1 = torch.relu(self.l1(sa))
        q1 = torch.relu(self.l2(q1))
        q1 = self.l3(q1)
        q2 = torch.relu(self.l4(sa))
        q2 = torch.relu(self.l5(q2))
        q2 = self.l6(q2)
        return q1, q2

    def Q1(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        sa = torch.cat([state, action], dim=1)
        q1 = torch.relu(self.l1(sa))
        q1 = torch.relu(self.l2(q1))
        q1 = self.l3(q1)
        return q1


class TD3Agent:
    """TD3 agent that learns a deterministic policy for continuous control.

    The agent maintains actor and critic networks along with their
    target counterparts.  Training samples are drawn either from a
    replay buffer or a demonstration buffer according to a
    time‐dependent mixing coefficient.  See the `train` method for
    details.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        actor_lr: float = 1e-3,
        critic_lr: float = 1e-3,
        discount: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)

        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.max_action = max_action
        self.discount = discount
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.total_it = 0

    def select_action(self, state: np.ndarray, noise_std: float = 0.0) -> np.ndarray:
        """Select an action from the current policy with optional exploration noise."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
        self.actor.train()
        if noise_std > 0.0:
            action += np.random.normal(0, noise_std, size=action.shape)
        return np.clip(action, -self.max_action, self.max_action)

    def train(
        self,
        replay_buffer: ReplayBuffer,
        demo_buffer: DemonstrationBuffer,
        batch_size: int,
        lambda_sample: float,
        iterations: int = 1,
    ) -> None:
        """Perform a number of gradient descent steps on the critic and actor.

        A mini‐batch is drawn from the demonstration buffer with
        probability ``lambda_sample`` (provided it contains enough
        samples); otherwise a mini‐batch is drawn from the replay
        buffer.  If neither buffer contains enough samples the call
        returns without updating the networks.
        """
        for _ in range(iterations):
            self.total_it += 1
            # Decide which buffer to sample from
            use_demo = random.random() < lambda_sample and len(demo_buffer) >= batch_size
            if use_demo:
                batch = demo_buffer.sample(batch_size)
            else:
                if len(replay_buffer) < batch_size:
                    return  # not enough data to train
                batch = replay_buffer.sample(batch_size)

            states, actions, rewards, next_states, dones = batch
            states = torch.FloatTensor(states).to(self.device)
            actions = torch.FloatTensor(actions).to(self.device)
            rewards = torch.FloatTensor(rewards).to(self.device)
            next_states = torch.FloatTensor(next_states).to(self.device)
            dones = torch.FloatTensor(dones).to(self.device)

            with torch.no_grad():
                # Add clipped noise to target actions
                noise = (torch.randn_like(actions) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                next_actions = (self.actor_target(next_states) + noise).clamp(-self.max_action, self.max_action)
                # Compute target Q values
                target_Q1, target_Q2 = self.critic_target(next_states, next_actions)
                target_Q = torch.min(target_Q1, target_Q2)
                target_Q = rewards + (1.0 - dones) * self.discount * target_Q

            # Get current Q estimates
            current_Q1, current_Q2 = self.critic(states, actions)
            # Compute critic loss
            critic_loss = nn.MSELoss()(current_Q1, target_Q) + nn.MSELoss()(current_Q2, target_Q)
            # Update critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            # Delayed policy updates
            if self.total_it % self.policy_delay == 0:
                # Compute actor loss (negative expected Q1)
                actor_action = self.actor(states)
                actor_loss = -self.critic.Q1(states, actor_action).mean()
                # Update actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                # Polyak averaging update of target networks
                self._update_targets()

    def _update_targets(self) -> None:
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def save(self, filepath: str) -> None:
        """Save the actor and critic parameters to disk."""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
        }, filepath)

    def load(self, filepath: str) -> None:
        """Load previously saved network parameters from disk."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        # Update targets to match loaded networks
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())