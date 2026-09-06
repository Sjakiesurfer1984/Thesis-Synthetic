"""The linear-Gaussian panel generator: the object of study.

Design document: ``synthetic_experiment_maths_and_design.md``, Sections 2-3.
Teaching page: "The Two Dials".

Two equations, nothing else:

    x_t = F x_{t-1} + w_t,   F = rho*I + kappa*Abar,   w_t ~ N(0, q^2 I)
    y_t = x_t + v_t,                                   v_t ~ N(0, sigma^2 I)

``x`` is the hidden state no model ever sees; ``y`` is all any model gets.
The two dials are ``kappa`` (coupling: creates the information a graph method
could use) and ``sigma`` (observation noise: creates the need for memory).

Why linear-Gaussian: it is the one class for which the optimal forecaster is
exactly computable (``oracle.py``), so the floor under every learnt model is a
theorem rather than another trained model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Panel:
    """One generated panel: the data, and the ground truth behind it.

    Attributes
    ----------
    x:
        Hidden states, shape (T, N). Ground truth; models never see it.
        Kept so forecasts can also be scored against the state as a
        noise-free secondary diagnostic.
    y:
        Observations, shape (T, N). The only model input.
    adjacency:
        The true wiring A, shape (N, N), entries in {0, 1}, no self-loops.
        Saved because structure-recovery metrics are scored against it.
    abar:
        Row-normalised wiring (rows sum to 1). The matrix inside F.
    rho, kappa, sigma, q:
        The generator parameters, recorded verbatim for provenance.
    seed:
        The panel seed. One seed fixes the wiring and every noise draw.
    """

    x: np.ndarray
    y: np.ndarray
    adjacency: np.ndarray
    abar: np.ndarray
    rho: float
    kappa: float
    sigma: float
    q: float
    seed: int

    @property
    def transition(self) -> np.ndarray:
        """F = rho*I + kappa*Abar: the complete dynamics in one matrix."""
        n = self.abar.shape[0]
        return self.rho * np.eye(n) + self.kappa * self.abar


def draw_wiring(n_series: int, k_neighbours: int, rng: np.random.Generator) -> np.ndarray:
    """Draw the true directed wiring: k distinct neighbours per series.

    Directed on purpose: j influencing i without i influencing j is a harder,
    more realistic recovery target than a symmetric graph. No self-loops;
    persistence is rho's job, not the graph's.
    """
    a = np.zeros((n_series, n_series))
    for i in range(n_series):
        others = [j for j in range(n_series) if j != i]
        neighbours = rng.choice(others, size=k_neighbours, replace=False)
        a[i, neighbours] = 1.0
    return a


def generate(
    n_series: int,
    n_steps: int,
    k_neighbours: int,
    rho: float,
    kappa: float,
    sigma: float,
    seed: int,
    q: float = 1.0,
    burn_in: int = 200,
) -> Panel:
    """Generate one panel under the two-equation model above.

    ``n_steps`` is the length AFTER burn-in: ``burn_in`` extra steps are
    simulated first and discarded, so the retained sample is drawn from the
    stationary distribution rather than from the arbitrary zero start.

    Raises
    ------
    ValueError
        If the dynamics are non-stationary. Because Abar has unit row sums its
        eigenvalues lie in [-1, 1], so rho + kappa < 1 guarantees stability;
        the assert below checks the spectral radius directly rather than the
        sufficient condition, so an exotic wiring cannot slip through.
    """
    rng = np.random.default_rng(seed)
    adjacency = draw_wiring(n_series, k_neighbours, rng)
    row_sums = adjacency.sum(axis=1, keepdims=True)
    abar = adjacency / row_sums

    transition = rho * np.eye(n_series) + kappa * abar
    radius = float(np.max(np.abs(np.linalg.eigvals(transition))))
    if radius >= 1.0:
        raise ValueError(f"non-stationary dynamics: spectral radius {radius:.4f} >= 1")

    total = n_steps + burn_in
    state_noise = q * rng.standard_normal((total, n_series))
    obs_noise = sigma * rng.standard_normal((total, n_series))

    x = np.zeros((total, n_series))
    for t in range(1, total):
        x[t] = transition @ x[t - 1] + state_noise[t]
    y = x + obs_noise

    return Panel(
        x=x[burn_in:], y=y[burn_in:], adjacency=adjacency, abar=abar,
        rho=rho, kappa=kappa, sigma=sigma, q=q, seed=seed,
    )
