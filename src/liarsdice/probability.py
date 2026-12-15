"""Exact bid odds.

With no wild ones each unseen die shows a given face independently with p = 1/F,
so the number of matching unseen dice is Binomial(n_unseen, p).  With wild ones
p = 2/F for faces != 1.  The probability that bid (q, f) is true for a player
holding k matching dice is therefore the binomial upper tail P[X >= q - k].
"""
from __future__ import annotations

from functools import lru_cache
from math import comb

import numpy as np

from .rules import Bid, GameConfig


@lru_cache(maxsize=None)
def binom_tail(n: int, p: float, k: int) -> float:
    """P[Binomial(n, p) >= k], computed exactly."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return float(sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def bid_truth_prob(bid: Bid, own_counts, n_unseen: int, cfg: GameConfig) -> float:
    """P(bid is true | my dice), treating every unseen die as uniform and independent."""
    k = cfg.count_face(own_counts, bid.face)
    return binom_tail(n_unseen, cfg.match_prob, bid.quantity - k)


def expected_count(bid_face: int, own_counts, n_unseen: int, cfg: GameConfig) -> float:
    return cfg.count_face(own_counts, bid_face) + n_unseen * cfg.match_prob


def breakeven_quantity(n_unseen: int, own_matching: int, cfg: GameConfig, level: float = 0.5) -> int:
    """Largest quantity q with P(at least q matching dice in total) >= ``level``."""
    q = own_matching
    while q < own_matching + n_unseen and binom_tail(n_unseen, cfg.match_prob, q + 1 - own_matching) >= level:
        q += 1
    return q


def counts_from_dice(dice, faces: int) -> np.ndarray:
    return np.bincount(np.asarray(dice, dtype=int) - 1, minlength=faces)
