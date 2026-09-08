"""Fitting and scoring one model on one panel.

The loop is sequence-order faithful for every model: windows slide forward
one step at a time, so the memory models carry genuine persistent state and
the window models see exactly their W observations. Loss is MSE on the next
observation (the design document, Section 4: under Gaussian noise the
MSE-optimal point forecast is the conditional mean, which is what the oracle
computes, so model and referee optimise the same target).

Training uses truncated backpropagation through time: gradients accumulate
over a chunk of steps, one optimiser step per chunk, and the carried memory
is detached at the boundary — the same treatment Tier 3's memory received in
the thesis (persistent forward state, gradients cut at the boundary).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from pathlib import Path

from src.generator import Panel
from src.model import Forecaster


@dataclass(frozen=True)
class Split:
    """Index boundaries into the panel's time axis (train < val < test)."""

    train_end: int
    val_end: int

    def segments(self, total: int) -> tuple[range, range, range]:
        """The three scored ranges of forecast targets."""
        return (range(self.train_end), range(self.train_end, self.val_end),
                range(self.val_end, total))


@dataclass
class FitResult:
    """Everything the store records about one completed fit."""

    val_mse: float
    test_mse_obs: float
    test_mse_state: float
    epochs_run: int
    train_seconds: float
    used_parameters: int
    attention_auc: float | None
    test_predictions: np.ndarray


def _windows(y: torch.Tensor, window: int) -> torch.Tensor:
    """(T, N) observations -> (T-window, N, window) sliding windows.

    Row t holds, per series, observations y[t..t+window-1]; the forecast
    target for that row is y[t+window]. Built once up front: the panel is
    small enough that materialising every window costs a few megabytes and
    removes indexing arithmetic from the hot loop.
    """
    t_total = y.shape[0]
    idx = torch.arange(window).unsqueeze(0) + torch.arange(t_total - window).unsqueeze(1)
    return y[idx].permute(0, 2, 1).contiguous()


def _sequence_pass(
    model: Forecaster, wins: torch.Tensor, collect_alpha: bool = False,
    frame_stride: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[int, np.ndarray]]]:
    """Run the whole sequence without gradients; return all forecasts.

    Used for validation and test scoring. The memory is reset first and then
    warmed by the full prefix, so test-segment forecasts condition on the
    entire history, exactly as a deployed forecaster would.

    ``frame_stride`` > 0 additionally captures the head-averaged (N, N)
    attention matrix every that-many steps, for the interactive viewer.
    Pure observation: the weights are fixed by this point and the captured
    tensors are detached copies, so dumping cannot move a result.
    """
    model.eval()
    model.reset_state()
    preds = []
    alpha_sum: torch.Tensor | None = None
    frames: list[tuple[int, np.ndarray]] = []
    with torch.no_grad():
        for t in range(wins.shape[0]):
            preds.append(model.step(wins[t], float(t)))
            if collect_alpha:
                alpha = model.last_alpha()
                if alpha is not None:
                    alpha_sum = alpha.sum(dim=0) if alpha_sum is None \
                        else alpha_sum + alpha.sum(dim=0)
                    if frame_stride and t % frame_stride == 0:
                        frames.append(
                            (t, alpha.mean(dim=0).cpu().numpy()
                             .astype(np.float16)))
    return torch.stack(preds), alpha_sum, frames


def attention_auc(alpha_mean: torch.Tensor, adjacency: np.ndarray) -> float:
    """AUC of the time-averaged attention against the true wiring.

    Treat each off-diagonal (i, j) pair's mean attention as a score for
    "j is a true neighbour of i". 0.5 = the learnt graph knows nothing about
    the wiring; 1.0 = perfect ranking. Diagonal excluded: self-attention is
    not an edge the generator defines.
    """
    n = adjacency.shape[0]
    mask = ~np.eye(n, dtype=bool)
    scores = alpha_mean.cpu().numpy()[mask]
    labels = adjacency[mask].astype(bool)
    pos, neg = scores[labels], scores[~labels]
    # Mann-Whitney formulation: P(random true edge outscores random non-edge).
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(order.size)
    ranks[order] = np.arange(1, order.size + 1)
    rank_sum = ranks[: pos.size].sum()
    return float((rank_sum - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def fit(
    model: Forecaster,
    panel: Panel,
    split: Split,
    learning_rate: float = 1e-3,
    max_epochs: int = 200,
    patience: int = 20,
    chunk: int = 100,
    grad_clip: float = 1.0,
    attention_dump: Path | None = None,
    attention_stride: int = 20,
) -> FitResult:
    """Train with early stopping on validation MSE; score the test segment."""
    started = time.perf_counter()
    y = torch.from_numpy(panel.y).to(torch.float32)
    x = torch.from_numpy(panel.x).to(torch.float32)
    wins = _windows(y, model.window)
    targets = y[model.window:]                       # target of row t is y[t+W]
    state_targets = x[model.window:]
    total = wins.shape[0]
    train_end = split.train_end - model.window
    val_end = split.val_end - model.window

    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_val, best_state, since_best, epochs = float("inf"), None, 0, 0

    for epoch in range(max_epochs):
        epochs = epoch + 1
        model.train()
        model.reset_state()
        for start in range(0, train_end, chunk):
            stop = min(start + chunk, train_end)
            optimiser.zero_grad()
            loss = torch.stack([
                ((model.step(wins[t], float(t)) - targets[t]) ** 2).mean()
                for t in range(start, stop)]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimiser.step()
            model.detach_state()                     # TBPTT boundary

        preds, _, _ = _sequence_pass(model, wins)
        val_mse = float(((preds[train_end:val_end] -
                          targets[train_end:val_end]) ** 2).mean())
        if val_mse < best_val - 1e-9:
            best_val, since_best = val_mse, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            since_best += 1
            if since_best >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    preds, alpha_sum, frames = _sequence_pass(
        model, wins, collect_alpha=True,
        frame_stride=attention_stride if attention_dump else 0)
    test_slice = slice(val_end, total)
    test_mse_obs = float(((preds[test_slice] - targets[test_slice]) ** 2).mean())
    test_mse_state = float(((preds[test_slice] - state_targets[test_slice]) ** 2).mean())

    auc: float | None = None
    if alpha_sum is not None:
        auc = attention_auc(alpha_sum / total, panel.adjacency)
    if attention_dump is not None and frames:
        # One compressed file per fit: the viewer's raw material. Steps are
        # window-row indices; the matching observation time is t + window.
        attention_dump.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            attention_dump,
            steps=np.array([t for t, _ in frames], dtype=np.int32),
            frames=np.stack([f for _, f in frames]),
            adjacency=panel.adjacency.astype(np.uint8),
            kappa=panel.kappa, sigma=panel.sigma, seed=panel.seed,
            window=model.window, val_end=split.val_end)

    return FitResult(
        val_mse=best_val, test_mse_obs=test_mse_obs,
        test_mse_state=test_mse_state, epochs_run=epochs,
        train_seconds=time.perf_counter() - started,
        used_parameters=model.used_parameters, attention_auc=auc,
        test_predictions=preds[test_slice].cpu().numpy(),
    )


def oracle_test_mse(panel: Panel, split: Split, window: int) -> tuple[float, float]:
    """The oracle's measured MSE on exactly the segment the models are scored on.

    Returns (mse against observations, mse against hidden states). Scored on
    the same target rows as ``fit`` so oracle and models are compared like
    for like; the falsifier test asserts the observation figure matches the
    theoretical floor within simulation error.
    """
    from src.oracle import run_oracle

    result = run_oracle(panel)
    # run_oracle's row t forecasts y[t+1]; fit's row t targets y[t+window].
    lo, hi = split.val_end - 1, panel.y.shape[0] - 1
    forecasts = result.forecasts[lo:hi]
    mse_obs = float(np.mean((forecasts - panel.y[lo + 1: hi + 1]) ** 2))
    mse_state = float(np.mean((forecasts - panel.x[lo + 1: hi + 1]) ** 2))
    return mse_obs, mse_state
