"""
environment.py
~~~~~~~~~~~~~~~~

This module defines the simulation environment for a permanent magnet
synchronous motor (PMSM) used in the adaptive control experiments.  The
environment encapsulates the continuous‐time dynamics of the motor, a
discrete‐time integration routine and the reward function used by the
reinforcement learning agent.

The model implemented here is deliberately simple to keep the code
transparent and reproducible.  It captures the coupling between the
electrical and mechanical subsystems, includes viscous friction and a
randomly varying load torque, and exposes the control voltages as the
action space.  All quantities are expressed in SI units (radians per
second for angular velocities, seconds for time, volts and amperes for
electrical signals).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Dict, Any


class MotorEnv:
    """Simulation environment for a PMSM motor control task.

    The state vector consists of the mechanical angular velocity
    ``omega_m`` (rad/s) and the direct and quadrature axis currents
    ``i_d`` and ``i_q`` (A).  The action vector contains the direct
    and quadrature axis stator voltages ``v_d`` and ``v_q`` (V).  A
    random load torque is applied at each integration step to model
    external disturbances.

    Parameters
    ----------
    dt : float
        Integration time step in seconds.
    omega_ref : float
        Desired reference speed (rad/s) the controller should track.
    alpha, beta, gamma : float
        Weights for the reward function terms: speed error,
        current magnitude and voltage magnitude respectively.
    max_voltage : float
        Maximum magnitude for each voltage component; the action
        values are saturated to the interval ``[-max_voltage, max_voltage]``.
    load_torque_range : Tuple[float, float]
        Range from which the external load torque (N·m) is sampled
        uniformly at each time step.
    seed : int, optional
        Seed for the internal random number generator.
    """

    def __init__(
        self,
        dt: float = 1e-3,
        omega_ref: float = 1000.0 * 2 * np.pi / 60.0,
        alpha: float = 1.0,
        beta: float = 0.1,
        gamma: float = 0.01,
        max_voltage: float = 200.0,
        load_torque_range: Tuple[float, float] = (0.0, 1.0),
        seed: int | None = None,
    ) -> None:
        self.dt = dt
        self.omega_ref = omega_ref
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.max_voltage = max_voltage
        self.load_torque_range = load_torque_range
        self.rng = np.random.default_rng(seed)

        # Motor parameters (matching the LaTeX description)
        self.J = 0.01  # rotor inertia (kg·m^2)
        self.B = 0.001  # viscous friction (N·m·s)
        self.p = 4  # number of pole pairs
        self.R = 0.5  # stator resistance (Ω)
        self.Ld = 8e-3  # d-axis inductance (H)
        self.Lq = 8e-3  # q-axis inductance (H)
        self.Phi_f = 0.08  # permanent magnet flux linkage (Wb)

        self.state: np.ndarray | None = None

    def reset(self, init_state: np.ndarray | None = None) -> np.ndarray:
        """Reset the environment to an initial state.

        If ``init_state`` is provided it will be used as the starting
        state; otherwise the environment samples an initial state from
        a small random distribution around the equilibrium.  Returns
        the initial state as a copy to prevent accidental outside
        modification.
        """
        if init_state is not None:
            self.state = np.array(init_state, dtype=float)
        else:
            # Start close to the desired operating point with small
            # perturbations in speed and currents.
            omega0 = self.omega_ref * (1.0 + 0.05 * (self.rng.random() - 0.5))
            i_d0 = 0.1 * (self.rng.random() - 0.5)
            i_q0 = 0.1 * (self.rng.random() - 0.5)
            self.state = np.array([omega0, i_d0, i_q0], dtype=float)
        return self.state.copy()

    # Core dynamics functions
    def _derivatives(self, state: np.ndarray, action: np.ndarray, load_torque: float) -> np.ndarray:
        """Compute the time derivatives of the state variables.

        Parameters
        ----------
        state : np.ndarray, shape (3,)
            Current state ``[omega_m, i_d, i_q]``.
        action : np.ndarray, shape (2,)
            Control voltages ``[v_d, v_q]``.
        load_torque : float
            External load torque applied to the rotor (N·m).

        Returns
        -------
        np.ndarray, shape (3,)
            Time derivatives ``[dω_m/dt, d i_d/dt, d i_q/dt]``.
        """
        omega_m, i_d, i_q = state
        v_d, v_q = action

        # Electrical angular speed (rad/s)
        omega_e = self.p * omega_m

        # Mechanical dynamics
        torque_em = (3.0 / 2.0) * self.p * (self.Phi_f * i_q + (self.Ld - self.Lq) * i_d * i_q)
        domega_dt = (torque_em - self.B * omega_m - load_torque) / self.J

        # Electrical dynamics in d-q coordinates
        di_d_dt = (v_d - self.R * i_d + omega_e * self.Lq * i_q - omega_e * self.Phi_f) / self.Ld
        di_q_dt = (v_q - self.R * i_q - omega_e * self.Ld * i_d) / self.Lq

        return np.array([domega_dt, di_d_dt, di_q_dt], dtype=float)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Advance the environment by one time step using the given action.

        Parameters
        ----------
        action : np.ndarray, shape (2,)
            Stator voltages ``[v_d, v_q]`` (V).  Voltages are clipped
            internally to the allowed range to avoid unrealistic values.

        Returns
        -------
        state : np.ndarray
            The next state after integration.
        reward : float
            Reward received from this transition.
        done : bool
            Whether the episode is terminated.  In this simplified
            environment we never terminate episodes early, so this is
            always ``False``.
        info : dict
            Additional diagnostic information.  Contains the load torque
            applied during this step.
        """
        assert self.state is not None, "Environment must be reset before stepping."
        # Clip the action to the allowed voltage range
        action_clipped = np.clip(action, -self.max_voltage, self.max_voltage)

        # Sample a random load torque within the specified range
        load_torque = self.rng.uniform(*self.load_torque_range)

        # Compute derivatives and integrate using Euler method
        derivatives = self._derivatives(self.state, action_clipped, load_torque)
        next_state = self.state + self.dt * derivatives

        # Compute reward based on the original (unclipped) action for fairness
        reward = self._compute_reward(self.state, action_clipped)

        # Update internal state
        self.state = next_state

        done = False  # continuous task, never terminating
        info: Dict[str, Any] = {"load_torque": load_torque}
        return next_state.copy(), reward, done, info

    def simulate_next_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Simulate one integration step from a given state and action.

        This helper is used to generate demonstration data for the
        reinforcement learning agent without disturbing the true
        environment state.

        Parameters
        ----------
        state : np.ndarray
            Current state.
        action : np.ndarray
            Control action.

        Returns
        -------
        next_state : np.ndarray
            The resulting state after one time step assuming a random
            load torque drawn from the environment's distribution.
        """
        load_torque = self.rng.uniform(*self.load_torque_range)
        derivatives = self._derivatives(state, action, load_torque)
        next_state = state + self.dt * derivatives
        return next_state

    def _compute_reward(self, state: np.ndarray, action: np.ndarray) -> float:
        """Compute the instantaneous reward.

        The reward penalises deviation from the desired speed,
        magnitudes of the stator currents and magnitudes of the control
        voltages.  It is defined such that higher values are better
        (negative penalties).

        Parameters
        ----------
        state : np.ndarray
            Current state ``[omega_m, i_d, i_q]``.
        action : np.ndarray
            Control action ``[v_d, v_q]``.

        Returns
        -------
        float
            The computed reward.
        """
        omega_m, i_d, i_q = state
        v_d, v_q = action
        error_term = (omega_m - self.omega_ref) ** 2
        current_term = i_d ** 2 + i_q ** 2
        voltage_term = v_d ** 2 + v_q ** 2
        reward = -self.alpha * error_term - self.beta * current_term - self.gamma * voltage_term
        return reward

    @property
    def state_dim(self) -> int:
        """Dimension of the state space."""
        return 3

    @property
    def action_dim(self) -> int:
        """Dimension of the action space."""
        return 2


def main():  # pragma: no cover
    """Simple manual test for the environment.

    When run as a script, this function instantiates the environment,
    runs a few random actions and prints the resulting states and
    rewards.  It can be used for quick sanity checks without
    launching the entire training pipeline.
    """
    env = MotorEnv()
    state = env.reset()
    print("Initial state:", state)
    for t in range(10):
        action = np.random.uniform(-env.max_voltage, env.max_voltage, size=2)
        next_state, reward, done, info = env.step(action)
        print(f"Step {t}: state={next_state}, reward={reward:.4f}, load_torque={info['load_torque']:.3f}")


if __name__ == "__main__":  # pragma: no cover
    main()