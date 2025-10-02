"""
utils.py
~~~~~~~~

Utility functions for computing performance metrics used in motor control
experiments.  These functions operate on sequences of states and
actions collected during evaluation episodes.  See the README for
definitions and interpretations of the metrics.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np


def compute_rmse(omega_traj: List[float], omega_ref: float) -> float:
    """Root mean square error of the speed trajectory relative to the reference."""
    omega_arr = np.array(omega_traj)
    mse = np.mean((omega_arr - omega_ref) ** 2)
    return float(np.sqrt(mse))


def compute_overshoot(omega_traj: List[float], omega_ref: float) -> float:
    """Compute the percentage overshoot relative to the reference speed.

    Returns zero if the trajectory never exceeds the reference.
    """
    max_omega = np.max(omega_traj)
    if max_omega <= omega_ref:
        return 0.0
    return float((max_omega - omega_ref) / omega_ref * 100.0)


def compute_settling_time(omega_traj: List[float], omega_ref: float, dt: float, tolerance: float = 0.02) -> float:
    """Determine the settling time.

    The settling time is defined as the earliest time such that for
    all subsequent times the absolute error remains within
    ``tolerance * omega_ref``.  If the trajectory never enters the
    tolerance band the function returns the full episode duration.
    """
    omega_arr = np.array(omega_traj)
    error = np.abs(omega_arr - omega_ref)
    threshold = tolerance * omega_ref
    for t in range(len(error)):
        if np.all(error[t:] <= threshold):
            return t * dt
    # Did not settle within episode; return total duration
    return len(omega_arr) * dt


def compute_energy(i_d_traj: List[float], i_q_traj: List[float], dt: float) -> float:
    """Approximate the copper loss energy consumption.

    The energy is computed as the time integral of the squared
    currents.  Although in practice the three phase currents depend
    on both d and q components and electrical angle, this simple
    formulation suffices for relative comparisons between control
    strategies.
    """
    i_d_arr = np.array(i_d_traj)
    i_q_arr = np.array(i_q_traj)
    power = i_d_arr ** 2 + i_q_arr ** 2
    return float(np.sum(power) * dt)


def compute_sigma_v(omega_traj: List[float]) -> float:
    """Compute the standard deviation of the speed trajectory."""
    omega_arr = np.array(omega_traj)
    return float(np.std(omega_arr))


def evaluate_metrics(traj: Dict[str, List[float]], omega_ref: float, dt: float) -> Dict[str, float]:
    """Compute a suite of metrics from a trajectory dictionary.

    Parameters
    ----------
    traj : dict of lists
        Dictionary containing keys ``'omega'``, ``'i_d'``, ``'i_q'``.
    omega_ref : float
        Reference speed (rad/s).
    dt : float
        Time step in seconds.

    Returns
    -------
    dict
        Dictionary of metric names to values.
    """
    omega_traj = traj['omega']
    i_d_traj = traj['i_d']
    i_q_traj = traj['i_q']
    metrics: Dict[str, float] = {}
    metrics['RMSE'] = compute_rmse(omega_traj, omega_ref)
    metrics['Overshoot (%)'] = compute_overshoot(omega_traj, omega_ref)
    metrics['SettlingTime (s)'] = compute_settling_time(omega_traj, omega_ref, dt)
    metrics['Energy'] = compute_energy(i_d_traj, i_q_traj, dt)
    metrics['Sigma_v'] = compute_sigma_v(omega_traj)
    return metrics