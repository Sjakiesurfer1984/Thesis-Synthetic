"""Pre-flight visual inspection: see the data before any model does.

Usage:
    uv run python -m src.inspect_panel --config configs/protocol.yaml \
        --kappa 0.3 --sigma 1.0 --seed 1
    uv run python -m src.inspect_panel --config configs/protocol.yaml --grid

The first form renders one panel sheet (six views plus the vital numbers) to
``output/inspection/``; the second renders a contact sheet with one thumbnail
per (kappa, sigma) cell of the protocol, all from the same panel seed, so the
whole grid can be eyeballed at once.

Why this exists: the thesis's cross-sectional collapse went unseen for a full
execution because nobody LOOKED at what the models were being fed relative to
what they were asked to produce. This tool is the human check that runs
before any training does. Each view answers one question:

  A  the true wiring          - what structure exists to be found
  B  lag-1 cross-correlation  - is that structure visible in the DATA
                                (B should echo A exactly when kappa > 0 and
                                dissolve into noise at kappa = 0)
  C  truth vs observations    - what the fog sigma actually looks like
  D  one model input window   - the literal (N x W) array a model receives
                                at one step, with its target column
  E  value distributions      - scale, symmetry, per-series spread
  F  autocorrelation          - how much yesterday says about today, and how
                                the fog dilutes it (obs ACF below truth ACF)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.generator import Panel, generate
from src.oracle import theoretical_floor

#: one hue for truth, one for observations, matching the teaching page.
TRUTH, OBS, ACCENT = "#6a7280", "#d97f2e", "#3b6fd4"


def _build(cfg: dict[str, Any], kappa: float, sigma: float, seed: int) -> Panel:
    """Generate the exact panel the sweep would generate for this cell."""
    proto = cfg["protocol"]
    n_steps: int = proto["train_steps"] + proto["val_steps"] + proto["test_steps"]
    return generate(
        n_series=proto["n_series"], n_steps=n_steps,
        k_neighbours=proto["k_neighbours"], rho=proto["rho"],
        kappa=kappa, sigma=sigma, seed=seed, q=proto["q"],
        burn_in=proto["burn_in"])


def _lag1_crosscorr(y: np.ndarray) -> np.ndarray:
    """corr(y_i(t), y_j(t-1)) for every ordered pair: the data's own echo of F.

    This is the picture a graph learner must effectively extract, so putting
    it beside the true wiring shows at a glance whether the coupling dial has
    left a visible fingerprint at this sigma.
    """
    a = (y[1:] - y[1:].mean(0)) / (y[1:].std(0) + 1e-12)
    b = (y[:-1] - y[:-1].mean(0)) / (y[:-1].std(0) + 1e-12)
    return (a.T @ b) / a.shape[0]


def _acf(series: np.ndarray, max_lag: int = 30) -> np.ndarray:
    """Autocorrelation of one series up to max_lag."""
    s = series - series.mean()
    denom = float(s @ s)
    return np.array([1.0] + [float(s[lag:] @ s[:-lag]) / denom
                             for lag in range(1, max_lag + 1)])


def sheet(cfg: dict[str, Any], kappa: float, sigma: float, seed: int,
          out_dir: Path) -> Path:
    """Render the six-view inspection sheet for one cell."""
    proto = cfg["protocol"]
    panel = _build(cfg, kappa, sigma, seed)
    window: int = proto["window"]
    show = 200                                     # steps drawn in view C

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9))
    fig.suptitle(
        f"Panel inspection   κ={kappa}  σ={sigma}  seed={seed}   "
        f"N={proto['n_series']}  T={panel.y.shape[0]} "
        f"(train {proto['train_steps']} / val {proto['val_steps']} / "
        f"test {proto['test_steps']})  window W={window}   "
        f"spectral radius {np.max(np.abs(np.linalg.eigvals(panel.transition))):.3f}   "
        f"oracle floor {theoretical_floor(panel):.3f}",
        fontsize=10.5, y=0.995)

    ax = axes[0, 0]
    ax.imshow(panel.adjacency, cmap="Greys", interpolation="nearest")
    ax.set_title("A  true wiring A (row i listens to col j)", fontsize=10)
    ax.set_xlabel("source series j"); ax.set_ylabel("target series i")

    ax = axes[0, 1]
    cc = _lag1_crosscorr(panel.y)
    np.fill_diagonal(cc, np.nan)                   # self-lag dwarfs the rest
    vmax = float(np.nanmax(np.abs(cc))) or 1.0
    im = ax.imshow(cc, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   interpolation="nearest")
    # Overlay the true edges as rings, so "does the data echo the wiring"
    # is answered inside one view instead of by comparing A and B by eye.
    edge_i, edge_j = np.nonzero(panel.adjacency)
    ax.scatter(edge_j, edge_i, s=12, facecolors="none", edgecolors="#1f2429",
               linewidths=0.5, alpha=0.8)
    ax.set_title("B  lag-1 cross-correlation of observations, true edges "
                 "ringed\n(rings should sit on red when κ>0; on noise when κ=0)",
                 fontsize=10)
    ax.set_xlabel("source series j (yesterday)"); ax.set_ylabel("target series i (today)")
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[0, 2]
    for i, offset in zip(range(3), (6.0, 0.0, -6.0)):
        ax.plot(panel.x[:show, i] + offset, color=TRUTH, lw=1.2)
        ax.scatter(range(show), panel.y[:show, i] + offset, s=3,
                   color=OBS, alpha=0.6)
        ax.text(show + 2, offset, f"series {i}", fontsize=8, color=TRUTH,
                va="center")
    ax.set_title(f"C  hidden truth (line) vs observations (dots), σ={sigma}",
                 fontsize=10)
    ax.set_xlabel("step"); ax.set_yticks([])
    ax.set_xlim(0, show + 26)

    ax = axes[1, 0]
    t0 = proto["train_steps"] // 2                 # a mid-training step
    win = panel.y[t0:t0 + window].T                # (N, W): the model input
    lim = float(np.max(np.abs(win))) or 1.0
    ax.imshow(win, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto",
              interpolation="nearest")
    ax.set_title(f"D  one input window at t={t0}: the (N×W) array a model "
                 f"receives\ntarget = column t+{window} (next observation)",
                 fontsize=10)
    ax.set_xlabel(f"lag within window (oldest → newest, W={window})")
    ax.set_ylabel("series")

    ax = axes[1, 1]
    ax.hist(panel.y.ravel(), bins=80, color=OBS, alpha=0.65,
            density=True, label="observations y")
    ax.hist(panel.x.ravel(), bins=80, color=TRUTH, alpha=0.55,
            density=True, label="hidden truth x")
    ax.set_title("E  value distributions (whole panel pooled)", fontsize=10)
    ax.legend(fontsize=8)
    stds = panel.y.std(axis=0)
    ax.text(0.02, 0.97, f"per-series std of y: {stds.min():.2f}–{stds.max():.2f}",
            transform=ax.transAxes, fontsize=8, va="top")

    ax = axes[1, 2]
    lags = np.arange(31)
    ax.plot(lags, _acf(panel.x[:, 0]), color=TRUTH, lw=1.6, label="truth x")
    ax.plot(lags, _acf(panel.y[:, 0]), color=OBS, lw=1.6, label="obs y")
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.set_title("F  autocorrelation, series 0\n"
                 "(gap between lines = what the fog destroys; memory's job)",
                 fontsize=10)
    ax.set_xlabel("lag (steps)"); ax.legend(fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"inspect_k{kappa}_s{sigma}_seed{seed}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def contact_sheet(cfg: dict[str, Any], seed: int, out_dir: Path) -> Path:
    """One thumbnail (series 0, truth vs obs, 150 steps) per protocol cell."""
    proto = cfg["protocol"]
    kappas, sigmas = proto["kappas"], proto["sigmas"]
    fig, axes = plt.subplots(len(sigmas), len(kappas),
                             figsize=(2.6 * len(kappas), 1.7 * len(sigmas)),
                             sharex=True)
    for si, sigma in enumerate(sigmas):
        for ki, kappa in enumerate(kappas):
            panel = _build(cfg, kappa, sigma, seed)
            ax = axes[si, ki]
            ax.plot(panel.x[:150, 0], color=TRUTH, lw=0.9)
            ax.scatter(range(150), panel.y[:150, 0], s=1.2, color=OBS,
                       alpha=0.55)
            ax.set_xticks([]); ax.set_yticks([])
            if si == 0:
                ax.set_title(f"κ={kappa}", fontsize=9)
            if ki == 0:
                ax.set_ylabel(f"σ={sigma}", fontsize=9)
    fig.suptitle(f"The whole grid at a glance: series 0, truth (line) vs "
                 f"observations (dots), seed {seed}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"contact_sheet_seed{seed}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--kappa", type=float, default=0.3)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--grid", action="store_true",
                        help="render the all-cells contact sheet instead")
    parser.add_argument("--out", default="output/inspection")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        cfg: dict[str, Any] = yaml.safe_load(handle)
    out = Path(args.out)
    if args.grid:
        print(f"wrote {contact_sheet(cfg, args.seed, out)}")
    else:
        print(f"wrote {sheet(cfg, args.kappa, args.sigma, args.seed, out)}")


if __name__ == "__main__":
    main()
