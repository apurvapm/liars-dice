"""Game engine: dealing, turn order, challenge resolution, elimination."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

from .rules import CALL, Bid, GameConfig


@dataclass
class Observation:
    """Everything a player may legally see when it is their turn."""

    player: int
    my_counts: np.ndarray            # face-count vector of own dice (index 0 = face 1)
    dice_left: tuple[int, ...]       # dice held by each seat (0 = eliminated)
    history: list[tuple[int, Bid]]   # (seat, bid) pairs made this round, in order
    cfg: GameConfig

    @property
    def current_bid(self) -> Bid | None:
        return self.history[-1][1] if self.history else None

    @property
    def total_dice(self) -> int:
        return int(sum(self.dice_left))

    @property
    def n_unseen(self) -> int:
        return self.total_dice - int(self.my_counts.sum())

    def legal_bids(self) -> list[Bid]:
        return self.cfg.legal_bids(self.current_bid, self.total_dice)

    def can_call(self) -> bool:
        return self.current_bid is not None


class Agent(Protocol):
    name: str

    def policy(self, obs: Observation) -> dict: ...

    def act(self, obs: Observation, rng: np.random.Generator): ...


@dataclass
class RoundRecord:
    starter: int
    hands: dict[int, np.ndarray]
    history: list[tuple[int, Bid]]
    caller: int
    bidder: int
    bid_true: bool
    loser: int


@dataclass
class GameResult:
    winner: int
    rounds: list[RoundRecord] = field(default_factory=list)


def _next_active(seat: int, dice_left: Sequence[int]) -> int:
    n = len(dice_left)
    for k in range(1, n + 1):
        s = (seat + k) % n
        if dice_left[s] > 0:
            return s
    raise RuntimeError("no active players")


def play_round(cfg: GameConfig, agents, dice_left: list[int], starter: int,
               rng: np.random.Generator) -> RoundRecord:
    hands = {
        s: np.bincount(rng.integers(1, cfg.faces + 1, size=d) - 1, minlength=cfg.faces)
        for s, d in enumerate(dice_left) if d > 0
    }
    history: list[tuple[int, Bid]] = []
    seat = starter
    total = sum(dice_left)
    while True:
        obs = Observation(seat, hands[seat].copy(), tuple(dice_left), list(history), cfg)
        action = agents[seat].act(obs, rng)
        if action == CALL:
            if not history:
                raise ValueError(f"{agents[seat].name} called with no bid on the table")
            bidder, bid = history[-1]
            table = sum(hands.values())
            bid_true = cfg.count_face(table, bid.face) >= bid.quantity
            loser = seat if bid_true else bidder
            rec = RoundRecord(starter, hands, history, seat, bidder, bid_true, loser)
            for a in agents:
                hook = getattr(a, "on_round_end", None)
                if hook:
                    hook(rec)
            return rec
        if not cfg.is_raise(action, obs.current_bid, total):
            raise ValueError(f"{agents[seat].name} made illegal bid {action} over {obs.current_bid}")
        history.append((seat, action))
        seat = _next_active(seat, dice_left)


def play_game(cfg: GameConfig, agents, rng: np.random.Generator, starter: int = 0,
              keep_log: bool = False) -> GameResult:
    assert len(agents) == cfg.n_players
    dice_left = [cfg.dice_per_player] * cfg.n_players
    result = GameResult(winner=-1)
    while sum(d > 0 for d in dice_left) > 1:
        rec = play_round(cfg, agents, dice_left, starter, rng)
        if keep_log:
            result.rounds.append(rec)
        dice_left[rec.loser] -= 1
        starter = rec.loser if dice_left[rec.loser] > 0 else _next_active(rec.loser, dice_left)
    result.winner = next(s for s, d in enumerate(dice_left) if d > 0)
    return result
