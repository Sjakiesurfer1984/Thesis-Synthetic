"""The Kalman oracle: the provably best forecaster for the generator.

Design document Section 6; derivation on the teaching page, Section 4.

For the linear-Gaussian generator the conditional mean of the state given all
observations so far is exactly computable by the predict/update recursion
below, and the conditional mean is the MSE-optimal estimate (three-line
proof in the design document, Section 6.1). Run with the TRUE F, Q and R,
this forecaster is the floor no learnt model can beat except by seed noise.

It is deliberately a cheat: it is told everything the learnt models must
discover. The distance from a learnt model to this floor is the total cost of
having to learn what the oracle is handed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.generator import Panel


@dataclass(frozen=True)
class OracleResult:
    """The oracle's forecasts and its exact error accounting.

    Attributes
    ----------
    forecasts:
        One-step-ahead forecasts of the OBSERVATION, shape (T-1, N):
        row t is the forecast of y[t+1] made after seeing y[0..t].
    theoretical_floor:
        The steady-state expected squared error per series for the
        observation target: diag(F P F^T + Q + R) averaged over series.
        Computable before any data exists; the falsifier test asserts the
        measured MSE matches it within simulation error.
    """

    forecasts: np.ndarray
    theoretical_floor: float


def run_oracle(panel: Panel) -> OracleResult:
    """Run the exact Kalman recursion over one panel.

    Predict:  xhat^- = F xhat,     P^- = F P F^T + Q
    Update:   K = P^-(P^- + R)^-1, xhat = xhat^- + K(y - xhat^-),
              P = (I - K) P^-

    The forecast of the next observation is F xhat, because tomorrow's
    observation is tomorrow's state plus noise with mean zero.

    R gains a tiny ridge so sigma = 0 (a legal dial setting: the memory dead
    zone) does not make P^- + R singular; at sigma = 0 the gain is I to
    numerical precision, which is itself one of the falsifier checks.
    """
    f = panel.transition
    n = f.shape[0]
    q_cov = (panel.q**2) * np.eye(n)
    r_cov = (panel.sigma**2 + 1e-12) * np.eye(n)
    identity = np.eye(n)

    xhat = np.zeros(n)
    p_cov = np.eye(n)
    forecasts = np.zeros((panel.y.shape[0] - 1, n))

    for t in range(panel.y.shape[0]):
        # Update on today's observation first, then forecast tomorrow's.
        p_pred = f @ p_cov @ f.T + q_cov
        gain = p_pred @ np.linalg.inv(p_pred + r_cov)
        x_pred = f @ xhat
        xhat = x_pred + gain @ (panel.y[t] - x_pred)
        p_cov = (identity - gain) @ p_pred
        if t < forecasts.shape[0]:
            forecasts[t] = f @ xhat

    return OracleResult(
        forecasts=forecasts,
        theoretical_floor=theoretical_floor(panel),
    )


def steady_state_covariance(panel: Panel, iterations: int = 500) -> np.ndarray:
    """The filtered covariance P the recursion converges to.

    Found by iterating the same predict/update covariance equations to a
    fixed point; convergence is geometric, so 500 iterations is far more
    than enough at every dial setting in the protocol.
    """
    f = panel.transition
    n = f.shape[0]
    q_cov = (panel.q**2) * np.eye(n)
    r_cov = (panel.sigma**2 + 1e-12) * np.eye(n)
    identity = np.eye(n)
    p_cov = np.eye(n)
    for _ in range(iterations):
        p_pred = f @ p_cov @ f.T + q_cov
        gain = p_pred @ np.linalg.inv(p_pred + r_cov)
        p_cov = (identity - gain) @ p_pred
    return p_cov


def theoretical_floor(panel: Panel) -> float:
    """Exact best-possible one-step MSE on the observation, per series.

    diag(F P F^T + Q + R): leftover doubt about today pushed forward, plus
    tomorrow's unpredictable state innovation (q^2), plus tomorrow's
    unpredictable measurement noise (sigma^2). Averaged over series because
    the protocol's wiring is statistically symmetric across them.
    """
    f = panel.transition
    n = f.shape[0]
    p_cov = steady_state_covariance(panel)
    m = f @ p_cov @ f.T + (panel.q**2) * np.eye(n) + (panel.sigma**2) * np.eye(n)
    return float(np.mean(np.diag(m)))
