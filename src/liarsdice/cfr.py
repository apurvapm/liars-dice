"""Exact equilibrium for heads-up, one-die-each Liar's Dice via CFR+.

Game size
---------
With one die each there are ``B = 2 * |biddable faces|`` possible bids (12 for a
standard d6 with no wilds).  Bids must strictly increase, so a betting history
is just the *set* of bids made: a bitmask over B bits -> 2**B = 4096 public
nodes, and ``6 * 4096`` information sets per player.  That is small enough to
solve to near-zero exploitability in pure numpy in about a minute.

Implementation
--------------
"Public-tree" (vectorised) CFR: we walk the tree of public betting histories
once per iteration and carry, for every node, a reach-probability *vector*
over each player's private roll.  Counterfactual values are vectors too, so a
single traversal updates all 6 information sets that share a public node.
We use CFR+ (regret flooring + linear averaging, alternating updates), and an
exact best-response traversal to measure exploitability.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .engine import Observation
from .rules import CALL, Bid, GameConfig


@dataclass
class SmallGame:
    faces: int = 6
    wild_ones: bool = False
    cfg: GameConfig = field(init=False)

    def __post_init__(self):
        self.cfg = GameConfig(n_players=2, dice_per_player=1, faces=self.faces, wild_ones=self.wild_ones)
        self.n_bids = self.cfg.n_bids(2)
        F = self.faces
        rolls = np.arange(1, F + 1)
        # truth[b, i, j]: is bid b true when P0 rolled i+1 and P1 rolled j+1
        self.truth = np.zeros((self.n_bids, F, F), dtype=bool)
        for b in range(self.n_bids):
            bid = self.cfg.bid_from_index(b)
            m = (rolls == bid.face) | ((rolls == 1) & self.wild_ones & (bid.face != 1))
            self.truth[b] = (m[:, None].astype(int) + m[None, :].astype(int)) >= bid.quantity
        self.chance = 1.0 / F**2

    # --- tree structure -------------------------------------------------
    @staticmethod
    def to_act(mask: int) -> int:
        return bin(mask).count("1") % 2

    @staticmethod
    def last_bid(mask: int) -> int:
        return mask.bit_length() - 1  # -1 at the root

    def actions(self, mask: int) -> list:
        """Action list at a node: CALL (if a bid exists) followed by every legal raise index."""
        last = self.last_bid(mask)
        acts = [CALL] if mask else []
        return acts + list(range(last + 1, self.n_bids))

    def call_utility(self, mask: int) -> np.ndarray:
        """U0[i, j]: payoff to P0 if the player to act calls now."""
        caller = self.to_act(mask)
        true = self.truth[self.last_bid(mask)]
        caller_wins = ~true
        u_caller = np.where(caller_wins, 1.0, -1.0)
        return u_caller if caller == 0 else -u_caller

    def history(self, mask: int) -> list[tuple[int, Bid]]:
        bids = [b for b in range(self.n_bids) if mask >> b & 1]
        return [(k % 2, self.cfg.bid_from_index(b)) for k, b in enumerate(bids)]

    def mask_from_history(self, history) -> int:
        m = 0
        for _, bid in history:
            m |= 1 << self.cfg.bid_index(bid)
        return m


Strategy = dict  # mask -> array [faces, n_actions]


def regret_matching(r: np.ndarray) -> np.ndarray:
    pos = np.maximum(r, 0.0)
    s = pos.sum(axis=1, keepdims=True)
    uniform = np.full_like(r, 1.0 / r.shape[1])
    return np.where(s > 0, pos / np.where(s > 0, s, 1.0), uniform)


class CFRSolver:
    def __init__(self, game: SmallGame):
        self.g = game
        self.regret: Strategy = {}
        self.strat_sum: Strategy = {}
        self.t = 0

    def _arrays(self, mask):
        if mask not in self.regret:
            n = len(self.g.actions(mask))
            self.regret[mask] = np.zeros((self.g.faces, n))
            self.strat_sum[mask] = np.zeros((self.g.faces, n))
        return self.regret[mask], self.strat_sum[mask]

    def _walk(self, mask: int, reach: list, upd: int) -> np.ndarray:
        """Returns the counterfactual value vector of player ``upd`` at this node."""
        g = self.g
        p = g.to_act(mask)
        opp_reach = reach[1 - upd]
        acts = g.actions(mask)
        R, S = self._arrays(mask)
        sigma = regret_matching(R)
        vals = np.zeros((g.faces, len(acts)))
        for a, act in enumerate(acts):
            if act == CALL:
                U = g.call_utility(mask) if upd == 0 else -g.call_utility(mask).T
                r = opp_reach if p == upd else opp_reach * sigma[:, a]
                vals[:, a] = g.chance * (U @ r)
            else:
                child_reach = list(reach)
                child_reach[p] = reach[p] * sigma[:, a]
                vals[:, a] = self._walk(mask | (1 << act), child_reach, upd)
        if p == upd:
            v = (sigma * vals).sum(axis=1)
            R += vals - v[:, None]
            np.maximum(R, 0.0, out=R)                      # CFR+ regret floor
            S += self.t * reach[p][:, None] * sigma         # linear averaging
            return v
        return vals.sum(axis=1)

    def iterate(self, n: int = 1):
        ones = np.ones(self.g.faces)
        for _ in range(n):
            self.t += 1
            for upd in (0, 1):
                self._walk(0, [ones, ones], upd)

    def average_strategy(self) -> Strategy:
        out = {}
        for mask, S in self.strat_sum.items():
            tot = S.sum(axis=1, keepdims=True)
            out[mask] = np.where(tot > 0, S / np.where(tot > 0, tot, 1.0), 1.0 / S.shape[1])
        return out


# --- evaluation -------------------------------------------------------------

def _lookup(strategy: Strategy, game: SmallGame, mask: int) -> np.ndarray:
    s = strategy.get(mask)
    if s is None:
        n = len(game.actions(mask))
        s = np.full((game.faces, n), 1.0 / n)
    return s


def best_response_value(game: SmallGame, strategy: Strategy, br_player: int) -> float:
    """Expected payoff of the best response for ``br_player`` against ``strategy`` for the other seat."""

    def walk(mask, opp_reach):
        p = game.to_act(mask)
        acts = game.actions(mask)
        sigma = _lookup(strategy, game, mask)
        vals = np.zeros((game.faces, len(acts)))
        for a, act in enumerate(acts):
            if act == CALL:
                U = game.call_utility(mask) if br_player == 0 else -game.call_utility(mask).T
                r = opp_reach if p == br_player else opp_reach * sigma[:, a]
                vals[:, a] = game.chance * (U @ r)
            elif p == br_player:
                vals[:, a] = walk(mask | (1 << act), opp_reach)
            else:
                vals[:, a] = walk(mask | (1 << act), opp_reach * sigma[:, a])
        return vals.max(axis=1) if p == br_player else vals.sum(axis=1)

    return float(walk(0, np.ones(game.faces)).sum())


def exploitability(game: SmallGame, strategy: Strategy) -> float:
    """(BR_0 + BR_1) / 2 for a symmetric-use strategy: 0 at a Nash equilibrium.

    ``strategy`` maps every public node to the acting seat's policy, i.e. it is a
    full profile.  NashConv = max_{s0} u0(s0, strat1) + max_{s1} u1(strat0, s1).
    """
    return 0.5 * (best_response_value(game, strategy, 0) + best_response_value(game, strategy, 1))


def profile_value(game: SmallGame, strat0: Strategy, strat1: Strategy) -> float:
    """Exact expected payoff to P0 when P0 plays ``strat0`` and P1 plays ``strat1``."""

    def walk(mask, r0, r1):
        p = game.to_act(mask)
        sigma = _lookup(strat0 if p == 0 else strat1, game, mask)
        total = 0.0
        for a, act in enumerate(game.actions(mask)):
            if act == CALL:
                total += game.chance * float(((r0 * sigma[:, a]) if p == 0 else r0)
                                             @ game.call_utility(mask)
                                             @ ((r1 * sigma[:, a]) if p == 1 else r1))
            elif p == 0:
                total += walk(mask | (1 << act), r0 * sigma[:, a], r1)
            else:
                total += walk(mask | (1 << act), r0, r1 * sigma[:, a])
        return total

    ones = np.ones(game.faces)
    return walk(0, ones, ones)


def heads_up_value(game: SmallGame, a: Strategy, b: Strategy) -> float:
    """Seat-averaged expected payoff of ``a`` against ``b``."""
    return 0.5 * (profile_value(game, a, b) - profile_value(game, b, a))


# --- bridges between agents and strategy tables ---------------------------

def strategy_from_agent(game: SmallGame, agent) -> Strategy:
    """Tabulate an agent's policy at every information set of the small game."""
    out: Strategy = {}
    for mask in range(1 << game.n_bids):
        acts = game.actions(mask)
        hist = game.history(mask)
        p = game.to_act(mask)
        table = np.zeros((game.faces, len(acts)))
        for roll in range(game.faces):
            counts = np.zeros(game.faces, dtype=int)
            counts[roll] = 1
            obs = Observation(p, counts, (1, 1), hist, game.cfg)
            for action, prob in agent.policy(obs).items():
                idx = 0 if action == CALL else acts.index(game.cfg.bid_index(action))
                table[roll, idx] += prob
        out[mask] = table
    return out


class TabularAgent:
    """Plays a strategy table inside the simulator (heads-up, one die each)."""

    def __init__(self, game: SmallGame, strategy: Strategy, name: str = "CFR+"):
        self.g, self.s, self.name = game, strategy, name

    def policy(self, obs: Observation) -> dict:
        mask = self.g.mask_from_history(obs.history)
        roll = int(np.argmax(obs.my_counts))
        acts = self.g.actions(mask)
        row = _lookup(self.s, self.g, mask)[roll]
        return {(CALL if a == CALL else self.g.cfg.bid_from_index(a)): float(p)
                for a, p in zip(acts, row) if p > 0}

    def act(self, obs, rng):
        from .agents import sample_action
        return sample_action(self.policy(obs), rng)
