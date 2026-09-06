"""The state axis of the factorial: how evidence is carried through time.

Strategy pattern (GoF), the second axis. Both strategies consume the same
per-series encoding e_i(t) (an MLP over the last W observations, built by the
model and shared across the whole factorial) and the same cross-series
message m_i(t) (from the graph strategy). They differ only in what, if
anything, persists between steps:

  - ``WindowState``  keeps nothing: the forecast is a readout of
    [e_i(t), m_i(t)]. What it knows about the past is exactly the W
    observations in its window, no more.
  - ``MemoryState``  carries Tier 3's persistent GRU memory: the message
    into the GRU is [e_i(t), m_i(t), memory_i, time_enc(t)], and the
    forecast reads [updated_memory_i, m_i(t)].

Recorded deviation from Tier 3's message form: Tier 3's message is
[attention_output, memory, time_enc] — the series' own features reach the
memory only THROUGH attention, which works there because its softmax always
carries self-attention mass. In this factorial the none-graph row forces the
message's attention part to exactly zero, and without a separate own-encoding
term that row would be a model that never sees the data. The own-encoding
term e_i(t) is therefore added to the message — identically in every row, so
the graph swap still changes exactly one thing.

Why the readout includes m: it mirrors Tier 3's head over
[updated_memory, attention_output], keeping the carried mechanism intact;
on the none row m is exactly zero and the readout reduces to memory alone.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from src.tier3_modules import TGNMemoryModule, TimeEncoding


class StateStrategy(ABC):
    """Turns (encoding, message) at step t into a per-series forecast."""

    @abstractmethod
    def forecast(self, encodings: torch.Tensor, message: torch.Tensor,
                 time_step: float) -> torch.Tensor:
        """(N,) one-step-ahead forecasts of the observation."""

    def reset(self) -> None:
        """Clear any carried state before a fresh sequence pass."""

    def detach(self) -> None:
        """Cut the gradient graph at a chunk boundary (TBPTT)."""


class WindowState(StateStrategy, nn.Module):
    """No carried state: readout of the current encoding and message."""

    def __init__(self, d_model: int) -> None:
        nn.Module.__init__(self)
        self.head = nn.Linear(2 * d_model, 1)

    def forecast(self, encodings: torch.Tensor, message: torch.Tensor,
                 time_step: float) -> torch.Tensor:
        combined = torch.cat([encodings, message], dim=-1)
        return self.head(combined).squeeze(-1)


class MemoryState(StateStrategy, nn.Module):
    """Tier 3's persistent GRU memory, carried across the whole sequence."""

    def __init__(self, num_series: int, d_model: int, time_dim: int = 16) -> None:
        nn.Module.__init__(self)
        # message = [own encoding, cross-series message, memory, time enc]
        message_dim = d_model + d_model + d_model + time_dim
        self.memory_module = TGNMemoryModule(
            num_series=num_series, memory_dim=d_model, message_dim=message_dim)
        self.time_encoding = TimeEncoding(num_frequencies=time_dim // 2)
        self.head = nn.Linear(2 * d_model, 1)

    def forecast(self, encodings: torch.Tensor, message: torch.Tensor,
                 time_step: float) -> torch.Tensor:
        n = encodings.shape[0]
        t = torch.tensor(time_step, device=encodings.device, dtype=encodings.dtype)
        time_enc = self.time_encoding(t).expand(n, -1)
        memory = self.memory_module.get_memory()
        gru_input = torch.cat([encodings, message, memory, time_enc], dim=-1)
        updated = self.memory_module.update(gru_input)
        combined = torch.cat([updated, message], dim=-1)
        return self.head(combined).squeeze(-1)

    def reset(self) -> None:
        self.memory_module.reset()

    def detach(self) -> None:
        self.memory_module.detach_memory()


def build_state_strategy(name: str, num_series: int, d_model: int) -> StateStrategy:
    """Factory keyed by the protocol's column names: window, memory."""
    if name == "window":
        return WindowState(d_model)
    if name == "memory":
        return MemoryState(num_series, d_model)
    raise ValueError(f"unknown state strategy: {name!r}")
