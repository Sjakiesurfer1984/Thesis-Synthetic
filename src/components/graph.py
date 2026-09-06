"""The graph axis of the factorial: where the mixing matrix comes from.

Strategy pattern (GoF): the forecaster composes one ``GraphStrategy`` and
never knows which. All three strategies drive the SAME value path — Tier 3's
``LatentGraphAttention`` with its W_V and W_O projections — and differ only
in the (H, N, N) mixing matrix handed to it:

  - ``NoGraph``      -> zeros:      message is exactly 0 (W_O has no bias)
  - ``TrueGraph``    -> Abar on every head, fixed: the cheat that bounds
                        what this model class achieves with perfect wiring
  - ``LatentGraph``  -> attention weights computed from the data, as Tier 3

Because none/true are implemented AS overrides into the latent module, the
one-change-per-model property is not a convention but a code path: the
ablation proofs in tests/test_ablation_proofs.py assert bit-identical outputs
under forced overrides.

Parameter accounting: every row constructs the full attention module, so the
scorer projections W_Q and W_K exist everywhere and initial state dicts are
identical across rows given one seed (proof P3). On the none/true rows the
scorers are never touched by the forward pass, receive no gradient, and are
excluded from the reported used-parameter count (``model.used_parameters``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from src.tier3_modules import LatentGraphAttention


class GraphStrategy(ABC):
    """Produces the cross-series message for one time step."""

    #: the shared value-path module; attached by the model after construction.
    attention: LatentGraphAttention

    #: whether this strategy's forward pass uses the W_Q/W_K scorers.
    uses_scorer: bool = False

    def bind(self, attention: LatentGraphAttention) -> None:
        """Attach the shared value-path module the strategy drives."""
        self.attention = attention

    @abstractmethod
    def message(self, encodings: torch.Tensor) -> torch.Tensor:
        """The (N, d_model) cross-series message for the current step."""

    def last_alpha(self) -> torch.Tensor | None:
        """The (H, N, N) mixing used at the most recent step, if meaningful."""
        return None


class NoGraph(GraphStrategy):
    """Mixing matrix zero: no cross-series information, by construction."""

    def message(self, encodings: torch.Tensor) -> torch.Tensor:
        n = encodings.shape[0]
        zeros = torch.zeros(self.attention.num_heads, n, n,
                            device=encodings.device, dtype=encodings.dtype)
        out = self.attention(encodings, alpha_override=zeros)
        assert isinstance(out, torch.Tensor)
        return out


class TrueGraph(GraphStrategy):
    """Mixing matrix fixed at the generator's own row-normalised wiring.

    The deliberate cheat: it is handed the ground truth every latent model
    must discover. Its score bounds the gain available to this model class
    at each dial setting; the recovery fraction is measured against it.
    """

    def __init__(self, abar: torch.Tensor) -> None:
        self._abar = abar

    def message(self, encodings: torch.Tensor) -> torch.Tensor:
        alpha = self._abar.to(encodings).expand(
            self.attention.num_heads, *self._abar.shape).contiguous()
        out = self.attention(encodings, alpha_override=alpha)
        assert isinstance(out, torch.Tensor)
        return out


class LatentGraph(GraphStrategy):
    """Mixing matrix inferred by attention from the data — the Tier 3 row."""

    uses_scorer = True

    def __init__(self) -> None:
        self._last: torch.Tensor | None = None

    def message(self, encodings: torch.Tensor) -> torch.Tensor:
        out, alpha = self.attention(encodings, return_attention=True)
        self._last = alpha
        return out

    def last_alpha(self) -> torch.Tensor | None:
        return self._last


def build_graph_strategy(name: str, abar: torch.Tensor) -> GraphStrategy:
    """Factory keyed by the protocol's row names: none, true, latent."""
    if name == "none":
        return NoGraph()
    if name == "true":
        return TrueGraph(abar)
    if name == "latent":
        return LatentGraph()
    raise ValueError(f"unknown graph strategy: {name!r}")
