"""Key repulsion: a training penalty that keeps later latent entries from becoming near-copies of earlier ones.

Personal exploration, outside the course report. A cluster of k copies of a key draws the readout's attention like one
entry with its logit raised by log k, so a loop that settles dilutes the answer's attention on its first 6 entries. Soft
dedup undoes that at inference by counting copies. This penalty asks instead whether training can stop the copies from
forming, so that steps past 6 have to write something new.

For latent entries 1..n of a row and layer l, c_l(i, j) is the cosine between the keys of entries i and j, averaged over
heads. Each later entry j > budget pays for every earlier entry it is too close to:

    penalty = mean over layers l, rows and later entries j of  sum_{i < j} max(0, c_l(i, j) - tau_l)

tau_l is set per layer from the base model (calibrate.py), so the penalty only fires on pairs that are as close as the
near-copies soft dedup already detects. Entries 1..budget never pay, so a 6-step pass is trained exactly as before.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def latent_key_cosines(cache, start: int, count: int) -> torch.Tensor:
    """[layers, batch, count, count]: head-averaged cosine between the keys of latent entries 1..count.

    `cache` is GPT-2's legacy past_key_values (one (key, value) pair per layer, key [batch, heads, columns, head_dim]),
    and latent entry j sits at column start + j - 1.
    """
    sims = []
    for key, _ in cache:
        keys = F.normalize(key[:, :, start:start + count].float(), dim=-1)
        sims.append((keys @ keys.transpose(-1, -2)).mean(1))
    return torch.stack(sims)


def later_pairs(count: int, budget: int, device=None) -> torch.Tensor:
    """[count, count] boolean: row j, column i is True for i < j with j past the budget (both 0-indexed, j >= budget)."""
    pairs = torch.ones(count, count, dtype=torch.bool, device=device).tril(-1)
    pairs[:budget] = False
    return pairs


def repulsion(sims: torch.Tensor, budget: int, tau: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """The penalty above, plus how many later entries still sit above tau with an earlier one (in any layer)."""
    layers, batch, count, _ = sims.shape
    if count <= budget:
        zero = sims.sum() * 0.0
        return zero, {"rep": 0.0, "over_tau": 0.0}
    pairs = later_pairs(count, budget, sims.device)
    excess = F.relu(sims - tau.to(sims.device).view(-1, 1, 1, 1)) * pairs
    per_entry = excess.sum(-1)[:, :, budget:]  # [layers, batch, later entries]
    penalty = per_entry.mean()
    with torch.no_grad():
        over = (per_entry > 0).any(0).float().mean()
    return penalty, {"rep": float(penalty), "over_tau": float(over)}
