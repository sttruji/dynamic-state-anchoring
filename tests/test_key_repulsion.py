"""Key repulsion's penalty (scripts/key_repulsion/repulsion.py)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "key_repulsion"))
from repulsion import later_pairs, latent_key_cosines, repulsion  # noqa: E402


def test_later_pairs_only_rows_past_the_budget():
    pairs = later_pairs(4, 2)
    assert not pairs[:2].any()
    assert pairs[2].tolist() == [True, True, False, False]
    assert pairs[3].tolist() == [True, True, True, False]


def test_no_penalty_within_the_budget():
    sims = torch.ones(3, 2, 6, 6, requires_grad=True)
    penalty, stats = repulsion(sims, 6, torch.full((3,), 0.9))
    assert float(penalty) == 0.0 and stats["over_tau"] == 0.0
    penalty.backward()  # still part of the graph, so a 6-step batch trains as before


def test_exact_copies_pay_per_earlier_entry():
    layers, batch, count, budget, tau = 2, 3, 8, 6, 0.9
    sims = torch.ones(layers, batch, count, count)
    penalty, stats = repulsion(sims, budget, torch.full((layers,), tau))
    # entry 7 has 6 earlier entries, entry 8 has 7: mean over the two later entries of (n_earlier * (1 - tau))
    assert float(penalty) == pytest.approx((6 + 7) / 2 * (1 - tau))
    assert stats["over_tau"] == 1.0


def test_pairs_below_tau_are_free_and_gradients_reach_offenders():
    sims = torch.full((1, 1, 8, 8), 0.5)
    sims[0, 0, 7, 2] = 0.99  # entry 8 copies entry 3
    sims.requires_grad_(True)
    penalty, stats = repulsion(sims, 6, torch.tensor([0.9]))
    assert float(penalty) == pytest.approx(0.09 / 2)
    assert stats["over_tau"] == 0.5
    penalty.backward()
    assert sims.grad[0, 0, 7, 2] > 0 and float(sims.grad.abs().sum()) == pytest.approx(float(sims.grad[0, 0, 7, 2]))


def test_latent_key_cosines_reads_the_latent_columns():
    batch, heads, question, count, dim = 2, 3, 5, 4, 8
    key = torch.randn(batch, heads, question + count, dim)
    key[:, :, question + 3] = key[:, :, question + 1] * 2.0  # entry 4 is a scaled copy of entry 2
    sims = latent_key_cosines(((key, key),), question, count)
    assert sims.shape == (1, batch, count, count)
    assert torch.allclose(sims[0, :, 3, 1], torch.ones(batch), atol=1e-5)
    assert torch.allclose(sims[0, :, 0, 0], torch.ones(batch), atol=1e-5)
