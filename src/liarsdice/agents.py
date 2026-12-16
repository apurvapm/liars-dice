"""Agents.

Every agent has ``policy(obs) -> {action: probability}``, so it can play in the
simulator and also be evaluated exactly in the small game.

The probabilistic agents call if ``1 - P(current bid true)`` beats the best
``P(r true)`` over legal raises ``r``, and otherwise make that raise. They only
differ in how ``P(bid true)`` is computed:

* ``BinomialAgent``: unseen dice are uniform, so it is a binomial tail.
* ``BayesianAgent``: a bidder is assumed to pick face f with probability
  softmax(beta * matching_count_f). The posterior over each opponent's hand is
  computed exactly by enumeration. beta = 0 gives the binomial agent.
* ``BluffingAgent``: the binomial agent, but with probability eps it raises on
  a random face.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial, log

import numpy as np

from .engine import Observation
from .probability import binom_tail
from .rules import CALL, Bid, GameConfig


def sample_action(policy: dict, rng: np.random.Generator):
    actions = list(policy)
    probs = np.fromiter(policy.values(), dtype=float, count=len(actions))
    return actions[rng.choice(len(actions), p=probs / probs.sum())]


class BaseAgent:
    name = "base"

    def policy(self, obs: Observation) -> dict:
        raise NotImplementedError

    def act(self, obs: Observation, rng: np.random.Generator):
        return sample_action(self.policy(obs), rng)

    def __repr__(self) -> str:
        return self.name


class RandomAgent(BaseAgent):
    """Uniform over 'call' and the next ``width`` legal raises."""

    def __init__(self, width: int = 6):
        self.width = width
        self.name = "Random"

    def policy(self, obs):
        acts = obs.legal_bids()[: self.width] + ([CALL] if obs.can_call() else [])
        return {a: 1 / len(acts) for a in acts}


class EVAgent(BaseAgent):
    """One-step expected-value rule. Subclasses provide ``truth_probs``."""

    def truth_probs(self, obs: Observation, bids: list[Bid]) -> np.ndarray:
        raise NotImplementedError

    def decide(self, obs: Observation):
        raises = obs.legal_bids()
        cur = obs.current_bid
        allb = raises + ([cur] if cur is not None else [])
        p = self.truth_probs(obs, allb)
        p_raise = p[: len(raises)]
        best_raise = raises[int(np.argmax(p_raise))] if raises else None
        best_p = float(p_raise.max()) if raises else -1.0
        if cur is not None and (1.0 - p[-1]) > best_p:
            return CALL, raises
        return best_raise, raises

    def policy(self, obs):
        action, _ = self.decide(obs)
        return {action: 1.0}


class BinomialAgent(EVAgent):
    def __init__(self):
        self.name = "Binomial-EV"

    def truth_probs(self, obs, bids):
        cfg, n = obs.cfg, obs.n_unseen
        return np.array([binom_tail(n, cfg.match_prob, b.quantity - cfg.count_face(obs.my_counts, b.face))
                         for b in bids])


class BluffingAgent(BinomialAgent):
    """With probability ``eps``, swap the raise for the cheapest raise on a random face."""

    def __init__(self, eps: float = 0.3):
        self.eps = eps
        self.name = f"Bluffer(eps={eps})"

    def policy(self, obs):
        action, raises = self.decide(obs)
        if action == CALL or not raises:
            return {action: 1.0}
        # cheapest legal raise for each biddable face
        cheapest: dict[int, Bid] = {}
        for b in raises:
            cheapest.setdefault(b.face, b)
        out = {action: 1.0 - self.eps}
        for b in cheapest.values():
            out[b] = out.get(b, 0.0) + self.eps / len(cheapest)
        return out


@lru_cache(maxsize=None)
def hand_space(n_dice: int, faces: int) -> tuple[np.ndarray, np.ndarray]:
    """All face-count vectors of ``n_dice`` dice and their log multinomial probabilities."""
    hands, logp = [], []
    for combo in combinations_with_replacement(range(faces), n_dice):
        c = np.bincount(np.array(combo, dtype=int), minlength=faces)
        hands.append(c)
        logp.append(log(factorial(n_dice)) - sum(log(factorial(x)) for x in c) - n_dice * log(faces))
    H = np.array(hands, dtype=int).reshape(-1, faces)
    return H, np.array(logp)


def matching(H: np.ndarray, face: int, cfg: GameConfig) -> np.ndarray:
    m = H[:, face - 1].copy()
    if cfg.wild_ones and face != 1:
        m += H[:, 0]
    return m


class BayesianAgent(EVAgent):
    def __init__(self, beta: float = 1.0):
        self.beta = beta
        self.name = f"Bayesian(beta={beta:g})"

    def posterior_weights(self, obs: Observation, seat: int) -> tuple[np.ndarray, np.ndarray]:
        cfg = obs.cfg
        H, logp = hand_space(obs.dice_left[seat], cfg.faces)
        faces = cfg.bid_faces
        M = np.stack([matching(H, f, cfg) for f in faces], axis=1)      # hands x biddable faces
        logits = self.beta * M
        log_soft = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        ll = logp.copy()
        for s, bid in obs.history:
            if s == seat:
                ll += log_soft[:, faces.index(bid.face)]
        w = np.exp(ll - ll.max())
        return H, w / w.sum()

    def unseen_count_dists(self, obs: Observation) -> dict[int, np.ndarray]:
        """Distribution of the matching count among unseen dice, per biddable face."""
        cfg = obs.cfg
        dists = {f: np.array([1.0]) for f in cfg.bid_faces}
        for seat, d in enumerate(obs.dice_left):
            if seat == obs.player or d == 0:
                continue
            H, w = self.posterior_weights(obs, seat)
            for f in cfg.bid_faces:
                marg = np.bincount(matching(H, f, cfg), weights=w, minlength=d + 1)
                dists[f] = np.convolve(dists[f], marg)
        return dists

    def truth_probs(self, obs, bids):
        dists = self.unseen_count_dists(obs)
        out = []
        for b in bids:
            need = b.quantity - obs.cfg.count_face(obs.my_counts, b.face)
            dist = dists[b.face]
            out.append(1.0 if need <= 0 else float(dist[need:].sum()))
        return np.array(out)
