"""The proofs the experiment stands on. If any fail, nothing else counts.

P1  latent with its mixing forced to zero is the none-graph model,
    output for output, under BOTH state backbones.
P2  latent with its mixing forced to the true wiring is the true-graph
    model, output for output, under BOTH state backbones.
P3  models on different graph rows built from one seed have identical
    initial parameters everywhere (the scorers exist in every row and are
    simply unused off the latent row), so a graph swap changes exactly the
    mixing matrix and nothing else.
P4  parity: the carried attention module reproduces the Tier 3 attention
    maths computed independently here, so "as in Tier 3" is a checked fact.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.components.graph import LatentGraph
from src.generator import generate
from src.model import Forecaster
from src.training import _windows

PANEL = generate(n_series=8, n_steps=120, k_neighbours=2,
                 rho=0.6, kappa=0.3, sigma=1.0, seed=7, burn_in=50)
ABAR = torch.from_numpy(PANEL.abar).to(torch.float32)
WINS = _windows(torch.from_numpy(PANEL.y).to(torch.float32), 10)


def build(graph: str, state: str) -> Forecaster:
    return Forecaster(graph=graph, state=state, num_series=8, abar=ABAR,
                      window=10, d_model=16, num_heads=4, seed=99)


def run_steps(model: Forecaster, steps: int = 30) -> torch.Tensor:
    model.eval()
    model.reset_state()
    with torch.no_grad():
        return torch.stack([model.step(WINS[t], float(t))
                            for t in range(steps)])


@pytest.mark.parametrize("state", ["window", "memory"])
def test_p1_latent_forced_to_zero_is_none(state: str) -> None:
    none_model = build("none", state)
    latent_model = build("latent", state)
    # Weight surgery: replace the latent strategy's mixing with zeros by
    # driving the shared module through the same override the none row uses.
    graph = latent_model._graph
    assert isinstance(graph, LatentGraph)

    def zero_message(encodings: torch.Tensor) -> torch.Tensor:
        n = encodings.shape[0]
        zeros = torch.zeros(latent_model.attention.num_heads, n, n)
        out = latent_model.attention(encodings, alpha_override=zeros)
        assert isinstance(out, torch.Tensor)
        return out

    graph.message = zero_message  # type: ignore[method-assign]
    assert torch.equal(run_steps(none_model), run_steps(latent_model))


@pytest.mark.parametrize("state", ["window", "memory"])
def test_p2_latent_forced_to_abar_is_true(state: str) -> None:
    true_model = build("true", state)
    latent_model = build("latent", state)
    graph = latent_model._graph
    assert isinstance(graph, LatentGraph)

    def abar_message(encodings: torch.Tensor) -> torch.Tensor:
        alpha = ABAR.expand(latent_model.attention.num_heads,
                            *ABAR.shape).contiguous()
        out = latent_model.attention(encodings, alpha_override=alpha)
        assert isinstance(out, torch.Tensor)
        return out

    graph.message = abar_message  # type: ignore[method-assign]
    assert torch.equal(run_steps(true_model), run_steps(latent_model))


@pytest.mark.parametrize("state", ["window", "memory"])
def test_p3_parameters_identical_across_graph_rows(state: str) -> None:
    dicts = [build(g, state).state_dict() for g in ("none", "true", "latent")]
    keys = set(dicts[0])
    for other in dicts[1:]:
        assert set(other) == keys
    for key in keys:
        assert torch.equal(dicts[0][key], dicts[1][key]), key
        assert torch.equal(dicts[0][key], dicts[2][key]), key


def test_p3_used_parameter_accounting() -> None:
    none_model, latent_model = build("none", "window"), build("latent", "window")
    scorer = sum(p.numel() for p in (latent_model.attention.W_Q.weight,
                                     latent_model.attention.W_K.weight))
    assert latent_model.used_parameters - none_model.used_parameters == scorer


def test_p4_attention_parity_with_tier3_maths() -> None:
    """The carried module equals the Tier 3 forward computed by hand."""
    model = build("latent", "window")
    att = model.attention
    x = torch.randn(8, 16)
    with torch.no_grad():
        carried = att(x)
        assert isinstance(carried, torch.Tensor)
        # Independent re-implementation of Tier 3's forward, from the thesis
        # source at commit 76ae398, using the module's own weights.
        n, h, d = 8, att.num_heads, att.head_dim
        q = (x @ att.W_Q.weight.T).view(n, h, d).permute(1, 0, 2)
        k = (x @ att.W_K.weight.T).view(n, h, d).permute(1, 0, 2)
        v = (x @ att.W_V.weight.T).view(n, h, d).permute(1, 0, 2)
        logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(d)
        alpha = torch.softmax(logits, dim=-1)
        out = torch.bmm(alpha, v).permute(1, 0, 2).contiguous().view(n, h * d)
        by_hand = out @ att.W_O.weight.T
    assert torch.allclose(carried, by_hand, atol=1e-6)
    # And the mixing is a genuine attention matrix: rows sum to one.
    assert np.allclose(alpha.sum(dim=-1).numpy(), 1.0, atol=1e-6)
