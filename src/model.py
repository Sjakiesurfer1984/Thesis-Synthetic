"""One forecaster, two plugged components: the whole 3x2 factorial.

Composition over inheritance: there are not six architectures, there is one
``Forecaster`` composed of a ``GraphStrategy`` (none / true / latent) and a
``StateStrategy`` (window / memory). The six protocol models are six
configurations of this class, exactly as the thesis's tiers were
configurations of one training loop.

Shared by every configuration, created in a fixed order so that one torch
seed gives identical initial values for every shared tensor across the graph
rows (proof P3):

  1. the per-series window encoder (MLP over the last W observations),
  2. the carried Tier 3 attention module (the value path all rows drive),
  3. the state strategy's parameters.

The per-step dataflow, identical in shape for all six models:

    e = encoder(window)          # (N, d_model)   own history, per series
    m = graph.message(e)         # (N, d_model)   cross-series information
    yhat = state.forecast(e, m)  # (N,)           one-step-ahead forecast

The graph strategy's entire influence is m; the state strategy never learns
which row produced it. That interface is the one-change-per-model property,
and tests/test_ablation_proofs.py holds it to bit-identical outputs.
"""
from __future__ import annotations

import torch
from torch import nn

from src.components.graph import GraphStrategy, build_graph_strategy
from src.components.state import StateStrategy, build_state_strategy
from src.tier3_modules import LatentGraphAttention

#: the six protocol models, id -> (graph row, state column).
MODEL_GRID: dict[str, tuple[str, str]] = {
    "M1": ("none", "window"),
    "M2": ("none", "memory"),
    "M3": ("true", "window"),
    "M4": ("true", "memory"),
    "M5": ("latent", "window"),
    "M6": ("latent", "memory"),
}


class Forecaster(nn.Module):
    """The one model. Six configurations of it are the experiment."""

    def __init__(
        self,
        graph: str,
        state: str,
        num_series: int,
        abar: torch.Tensor,
        window: int = 20,
        d_model: int = 32,
        num_heads: int = 4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.window = window
        self.graph_name, self.state_name = graph, state

        # One seed fixes every initial draw; construction order is fixed so
        # the shared draws are identical across graph rows (see module doc).
        torch.manual_seed(seed)
        self.encoder = nn.Sequential(
            nn.Linear(window, d_model), nn.Tanh(), nn.Linear(d_model, d_model))
        self.attention = LatentGraphAttention(
            in_dim=d_model, d_model=d_model,
            num_heads=num_heads, head_dim=d_model // num_heads, dropout=0.0)
        self._state_module: StateStrategy = build_state_strategy(
            state, num_series, d_model)
        if isinstance(self._state_module, nn.Module):
            self.add_module("state_module", self._state_module)

        self._graph: GraphStrategy = build_graph_strategy(graph, abar)
        self._graph.bind(self.attention)

    # ------------------------------------------------------------------ API
    def step(self, window_obs: torch.Tensor, time_step: float) -> torch.Tensor:
        """One forecasting step.

        ``window_obs`` is (N, W): each series' last W observations, oldest
        first. Returns (N,) forecasts of the next observation.
        """
        encodings = self.encoder(window_obs)
        message = self._graph.message(encodings)
        return self._state_module.forecast(encodings, message, time_step)

    def last_alpha(self) -> torch.Tensor | None:
        """The latest (H, N, N) mixing, for structure-recovery scoring."""
        return self._graph.last_alpha()

    def reset_state(self) -> None:
        """Clear carried memory before a fresh pass over a sequence."""
        self._state_module.reset()

    def detach_state(self) -> None:
        """TBPTT chunk boundary: keep the state, cut the gradient graph."""
        self._state_module.detach()

    @property
    def used_parameters(self) -> int:
        """Trainable parameters the forward pass actually touches.

        The scorer projections W_Q/W_K exist in every row (so initial state
        dicts match across rows, proof P3) but only the latent row's forward
        pass reads them; the other rows report counts without them.
        """
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if not self._graph.uses_scorer:
            total -= sum(p.numel() for p in
                         (self.attention.W_Q.weight, self.attention.W_K.weight))
        return total


def build_model(model_id: str, num_series: int, abar: torch.Tensor,
                window: int, d_model: int, num_heads: int,
                seed: int) -> Forecaster:
    """Construct one of M1..M6 by its protocol id."""
    graph, state = MODEL_GRID[model_id]
    return Forecaster(graph=graph, state=state, num_series=num_series,
                      abar=abar, window=window, d_model=d_model,
                      num_heads=num_heads, seed=seed)
