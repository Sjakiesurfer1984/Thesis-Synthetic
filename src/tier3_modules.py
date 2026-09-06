"""Modules carried over from the thesis training pipeline, near-verbatim.

Source: thesis-training-pipeline (github.com/Sjakiesurfer1984/Thesis) at the
corrected-execution tag ``results-2026-08-16`` (commit 76ae398):

  - ``LatentGraphAttention``  from src/models/tier3/model.py
  - ``TGNMemoryModule``       from src/common/modules/tgn_memory.py
  - ``TimeEncoding``          from src/common/modules/time_encoding.py

Carried rather than reimplemented so that "a latent graph learnt by attention
as in Tier 3" is literally true. A parity test (tests/test_ablation_proofs.py)
guards the attention maths against drift.

Recorded deviations from the source, and nothing else is changed:

  1. ``LatentGraphAttention.forward`` gains an ``alpha_override`` argument:
     when given, the (H, N, N) attention weights are REPLACED by the override
     before the value mixing. This is the weight-surgery hook the ablation
     proofs P1 (override = zeros -> identical to the no-graph model) and
     P2 (override = Abar on every head -> identical to the true-graph model)
     are built on. With ``alpha_override=None`` the computation is the
     source's, unchanged.
  2. The instrumented forward paths (gate capture, logit capture) are not
     carried: this study records forecasts and attention weights only.
  3. Dropout defaults to 0.0 here where the source defaulted to 0.1: this
     study holds regularisation fixed and out of the way (protocol.yaml),
     and a dropout of 0 also makes the P1/P2 bit-identity proofs exact
     rather than distribution-level.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class LatentGraphAttention(nn.Module):
    """Multi-head self-attention whose score matrix IS the inferred graph.

    Continuous, asymmetric, recomputed per time step, never sparsified:
    every entry of a softmax is strictly positive. Verbatim Tier 3 apart
    from the recorded deviations in the module docstring.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        num_heads: int = 4,
        head_dim: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = math.sqrt(head_dim)
        self.W_Q = nn.Linear(in_dim, num_heads * head_dim, bias=False)
        self.W_K = nn.Linear(in_dim, num_heads * head_dim, bias=False)
        self.W_V = nn.Linear(in_dim, num_heads * head_dim, bias=False)
        self.W_O = nn.Linear(num_heads * head_dim, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        alpha_override: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Mix the value projections by attention (or by the override).

        ``x`` is (N, in_dim). Returns (N, d_model), plus the (H, N, N)
        attention weights when ``return_attention`` is True.
        """
        n = x.shape[0]
        h, d = self.num_heads, self.head_dim

        v = self.W_V(x).view(n, h, d).permute(1, 0, 2)

        if alpha_override is not None:
            # Weight surgery: the mixing matrix is imposed, the value path
            # (W_V, W_O) runs unchanged. This is the ONLY branch point, so
            # the P1/P2 identities test the genuine shared code path.
            attn_weights = alpha_override
        else:
            q = self.W_Q(x).view(n, h, d).permute(1, 0, 2)
            k = self.W_K(x).view(n, h, d).permute(1, 0, 2)
            logits = torch.bmm(q, k.transpose(1, 2)) / self.scale
            attn_weights = F.softmax(logits, dim=-1)

        attn_dropped = self.attn_dropout(attn_weights)
        out = torch.bmm(attn_dropped, v)
        out = out.permute(1, 0, 2).contiguous().view(n, h * d)
        output = self.W_O(out)

        if return_attention:
            return output, attn_weights.detach()
        return output


class TGNMemoryModule(nn.Module):
    """Persistent per-series memory with GRU updates. Verbatim Tier 2/3 core.

    The memory is a buffer, not a parameter: it persists across forward
    calls, gradients flow through the current step, and ``detach_memory``
    cuts the graph at chunk boundaries (one-step truncated BPTT with
    persistent forward state, the standard TGN treatment and the one the
    thesis documents in its Section 3.4.5).
    """

    def __init__(self, num_series: int, memory_dim: int, message_dim: int) -> None:
        super().__init__()
        self.num_series = num_series
        self.memory_dim = memory_dim
        self.message_dim = message_dim
        self.gru = nn.GRUCell(input_size=message_dim, hidden_size=memory_dim)
        self.register_buffer("memory", torch.zeros(num_series, memory_dim))

    def get_memory(self) -> torch.Tensor:
        """Current memory, (N, memory_dim), part of the computation graph."""
        return self.memory

    def update(self, messages: torch.Tensor) -> torch.Tensor:
        """One GRU step for every series at once; stores and returns it."""
        updated = self.gru(messages, self.memory)
        self.memory = updated
        return updated

    def reset(self) -> None:
        """Cold start: all memories to zero."""
        self.memory = torch.zeros_like(self.memory)

    def detach_memory(self) -> None:
        """Cut the gradient graph at a chunk boundary; keep the state."""
        self.memory = self.memory.detach()


class TimeEncoding(nn.Module):
    """Learnable Fourier features of the time index (Xu et al., 2020, TGAT).

    Carried for architectural fidelity to Tier 3. On this study's regular
    daily grid the encoding is near-constant, which is exactly the point
    the thesis's Section 7.5 makes; it stays so that the memory cell here
    is the memory cell there.
    """

    def __init__(self, num_frequencies: int = 8) -> None:
        super().__init__()
        self.omega = nn.Parameter(torch.randn(num_frequencies) * 0.1)
        self.output_dim = num_frequencies * 2

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """(N,) or scalar time values -> (N, 2K) cos/sin features."""
        if t.dim() == 0:
            t = t.unsqueeze(0)
        phases = t.unsqueeze(-1) * self.omega.unsqueeze(0)
        return torch.cat([torch.cos(phases), torch.sin(phases)], dim=-1)
