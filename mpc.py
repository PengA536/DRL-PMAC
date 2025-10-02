"""
mpc.py
~~~~~~~

Model predictive controller and linear quadratic regulator for the
permanent magnet synchronous motor environment.  The functions in
this module provide a simple, approximate short‐horizon optimal
controller that can be used both as a baseline and as a source of
high‐quality demonstrations for the reinforcement learning agent.

The controller operates by linearising the nonlinear motor dynamics
around the current state and control input, discretising the
linearised system, solving a discrete algebraic Riccati equation
to obtain the LQR feedback gain, and returning a control action
that minimises a quadratic cost function on the state error and
control effort.  No explicit horizon is used; the infinite‐horizon
LQR solution serves as a one–step model predictive control law.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
from typing import Tuple

from .environment import MotorEnv


class MPCController:
    """A simple linearised model predictive controller for the motor.

    Parameters
    ----------
    env : MotorEnv
        The environment from which to obtain dynamics and parameters.
    Q : np.ndarray, shape (n, n)
        State cost matrix for the LQR problem.
    R : np.ndarray, shape (m, m)
        Input cost matrix for the LQR problem.
    """

    def __init__(self, env: MotorEnv, Q: np.ndarray | None = None, R: np.ndarray | None = None) -> None:
        self.env = env
        n = env.state_dim
        m = env.action_dim
        # Default weight matrices if not provided
        self.Q = Q if Q is not None else np.diag([10.0, 1.0, 1.0])
        self.R = R if R is not None else np.diag([0.1, 0.1])
        assert self.Q.shape == (n, n)
        assert self.R.shape == (m, m)

    def linearise(self, state: np.ndarray, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Linearise the dynamics around a given state and input.

        Returns the continuous‐time system matrices A_c and B_c such
        that ``dx/dt = A_c @ x + B_c @ u`` in a neighbourhood of the
        operating point ``(state, action)``.  The linearisation is
        computed numerically using finite differences.
        """
        eps = 1e-5
        n = self.env.state_dim
        m = self.env.action_dim
        A_c = np.zeros((n, n))
        B_c = np.zeros((n, m))
        # Compute baseline derivative
        load_torque = 0.0  # we ignore disturbance in linearisation
        f0 = self.env._derivatives(state, action, load_torque)
        # Partial derivatives w.r.t. state variables
        for i in range(n):
            dx = np.zeros(n)
            dx[i] = eps
            f_dx = self.env._derivatives(state + dx, action, load_torque)
            A_c[:, i] = (f_dx - f0) / eps
        # Partial derivatives w.r.t. input variables
        for j in range(m):
            du = np.zeros(m)
            du[j] = eps
            f_du = self.env._derivatives(state, action + du, load_torque)
            B_c[:, j] = (f_du - f0) / eps
        return A_c, B_c

    def lqr_gain(self, A_d: np.ndarray, B_d: np.ndarray) -> np.ndarray:
        """Solve the discrete Riccati equation and compute the LQR gain.

        Returns the feedback matrix K such that u = -K x.
        """
        P = la.solve_discrete_are(A_d, B_d, self.Q, self.R)
        # Compute the LQR gain
        K = np.linalg.inv(self.R) @ B_d.T @ P
        return K

    def mpc_action(self, state: np.ndarray) -> np.ndarray:
        """Compute the one‐step MPC (LQR) action for a given state.

        The function linearises the dynamics around the current
        state and a zero control input, discretises the linearised
        system using Euler integration, solves the Riccati equation
        and computes the LQR feedback law.  The resulting voltage
        command is saturated to the environment's voltage limits.
        """
        # Use zero input for the linearisation operating point
        u0 = np.zeros(self.env.action_dim)
        A_c, B_c = self.linearise(state, u0)
        # Discretise the linearised system via Euler method
        dt = self.env.dt
        A_d = np.eye(self.env.state_dim) + A_c * dt
        B_d = B_c * dt
        # Solve for feedback gain
        K = self.lqr_gain(A_d, B_d)
        # Reference state: desired speed and zero currents
        x_ref = np.array([self.env.omega_ref, 0.0, 0.0])
        x_error = state - x_ref
        # Compute the control input
        u = -K @ x_error
        # Clip to voltage limits
        u_clipped = np.clip(u, -self.env.max_voltage, self.env.max_voltage)
        return u_clipped


def main():  # pragma: no cover
    """Simple test of the MPC controller.

    When executed directly, this function instantiates the motor
    environment and the controller, then applies the controller in a
    closed loop for a few steps.  The state and control actions are
    printed to the console.
    """
    env = MotorEnv()
    controller = MPCController(env)
    state = env.reset()
    for t in range(10):
        mpc_u = controller.mpc_action(state)
        next_state, reward, _, info = env.step(mpc_u)
        print(f"t={t}, state={state}, action={mpc_u}, reward={reward:.4f}")
        state = next_state


if __name__ == "__main__":  # pragma: no cover
    main()