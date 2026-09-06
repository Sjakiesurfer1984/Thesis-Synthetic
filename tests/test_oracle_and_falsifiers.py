"""The referee and the dead zones: checks the maths says must hold.

F1  The oracle's measured test MSE matches its theoretical floor
    diag(F P F^T + Q + R) within simulation error.
F2  sigma = 0: the steady-state Kalman gain is the identity (copy the
    reading; memory worthless) and the floor collapses to q^2.
F3  kappa = 0: the gain's off-diagonal is zero (series decoupled; graphs
    worthless) and F is diagonal.
F4  The generator refuses non-stationary dynamics and is deterministic
    per seed.
F5  The design document's two-series worked example, to four decimals.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.generator import Panel, generate
from src.oracle import run_oracle, steady_state_covariance, theoretical_floor


def make_panel(kappa: float, sigma: float, seed: int = 3,
               n_steps: int = 4000) -> Panel:
    return generate(n_series=10, n_steps=n_steps, k_neighbours=3,
                    rho=0.6, kappa=kappa, sigma=sigma, seed=seed)


def steady_gain(panel: Panel) -> np.ndarray:
    """The Kalman gain at the steady-state covariance."""
    f = panel.transition
    n = f.shape[0]
    p_pred = f @ steady_state_covariance(panel) @ f.T + (panel.q**2) * np.eye(n)
    r_cov = (panel.sigma**2 + 1e-12) * np.eye(n)
    return p_pred @ np.linalg.inv(p_pred + r_cov)


def test_f1_measured_oracle_mse_matches_theoretical_floor() -> None:
    panel = make_panel(kappa=0.3, sigma=1.0)
    result = run_oracle(panel)
    measured = float(np.mean((result.forecasts - panel.y[1:]) ** 2))
    # 4000 steps x 10 series of squared Gaussians: a few percent tolerance.
    assert measured == pytest.approx(result.theoretical_floor, rel=0.05)


def test_f2_sigma_zero_kills_memory() -> None:
    panel = make_panel(kappa=0.3, sigma=0.0)
    gain = steady_gain(panel)
    assert np.allclose(gain, np.eye(10), atol=1e-6)          # copy the reading
    assert theoretical_floor(panel) == pytest.approx(1.0, abs=1e-6)  # q^2


def test_f3_kappa_zero_kills_graphs() -> None:
    panel = make_panel(kappa=0.0, sigma=1.0)
    off_diag = panel.transition - np.diag(np.diag(panel.transition))
    assert np.allclose(off_diag, 0.0)
    gain = steady_gain(panel)
    assert np.allclose(gain - np.diag(np.diag(gain)), 0.0, atol=1e-9)


def test_f4_stability_guard_and_determinism() -> None:
    with pytest.raises(ValueError):
        generate(n_series=6, n_steps=50, k_neighbours=2,
                 rho=0.8, kappa=0.3, sigma=1.0, seed=1)
    a = generate(n_series=6, n_steps=50, k_neighbours=2,
                 rho=0.6, kappa=0.2, sigma=1.0, seed=5)
    b = generate(n_series=6, n_steps=50, k_neighbours=2,
                 rho=0.6, kappa=0.2, sigma=1.0, seed=5)
    assert np.array_equal(a.y, b.y) and np.array_equal(a.adjacency, b.adjacency)


def test_f5_design_document_worked_example() -> None:
    """Section 7 of the design document, to the printed decimals."""
    f = np.array([[0.6, 0.3], [0.3, 0.6]])
    # Simulation step.
    x1 = f @ np.array([1.0, -0.5]) + np.array([0.2, -0.1])
    assert np.allclose(x1, [0.65, -0.10])
    y1 = x1 + np.array([-0.3, 0.4])
    assert np.allclose(y1, [0.35, 0.30])
    # Filter step from the document's starting belief.
    x_pred = f @ np.array([0.8, -0.4])
    p_pred = f @ (0.5 * np.eye(2)) @ f.T + np.eye(2)
    assert np.allclose(p_pred, [[1.225, 0.18], [0.18, 1.225]])
    gain = p_pred @ np.linalg.inv(p_pred + np.eye(2))
    assert np.allclose(gain, [[0.5476, 0.0366], [0.0366, 0.5476]], atol=5e-5)
    x_upd = x_pred + gain @ (y1 - x_pred)
    assert np.allclose(x_upd, [0.3655, 0.1639], atol=5e-5)
    assert np.allclose(f @ x_upd, [0.2685, 0.2080], atol=5e-5)
    # Steady-state floor at these settings: 2.265 per the document.
    panel = Panel(x=np.zeros((2, 2)), y=np.zeros((2, 2)),
                  adjacency=np.array([[0., 1.], [1., 0.]]),
                  abar=np.array([[0., 1.], [1., 0.]]),
                  rho=0.6, kappa=0.3, sigma=1.0, q=1.0, seed=0)
    assert theoretical_floor(panel) == pytest.approx(2.265, abs=5e-4)
