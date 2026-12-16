"""Ruleset, bid encoding and legality.

* Each player hides ``dice_per_player`` dice with ``faces`` faces.
* A bid ``(q, f)`` says at least q dice on the table show face f.
* A raise must be higher: (q, f) < (q', f') if q < q', or q == q' and f < f'.
* The next player can call "liar" instead. If the bid is true the caller
  loses a die, otherwise the bidder does.
* With ``wild_ones``, ones count as every face and can't be bid.
* The loser opens the next round. A player with no dice is out.

Bids are totally ordered, so each one maps to an integer index.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple


class Bid(NamedTuple):
    quantity: int
    face: int

    def __str__(self) -> str:
        return f"{self.quantity}x{self.face}"


CALL = "call"


@dataclass(frozen=True)
class GameConfig:
    n_players: int = 2
    dice_per_player: int = 5
    faces: int = 6
    wild_ones: bool = False

    @property
    def bid_faces(self) -> tuple[int, ...]:
        start = 2 if self.wild_ones else 1
        return tuple(range(start, self.faces + 1))

    @property
    def match_prob(self) -> float:
        """Probability that one unseen die counts towards a biddable face."""
        return (2 if self.wild_ones else 1) / self.faces

    def bid_index(self, bid: Bid, total_dice: int | None = None) -> int:
        fs = self.bid_faces
        return (bid.quantity - 1) * len(fs) + fs.index(bid.face)

    def bid_from_index(self, idx: int) -> Bid:
        fs = self.bid_faces
        return Bid(idx // len(fs) + 1, fs[idx % len(fs)])

    def n_bids(self, total_dice: int) -> int:
        return total_dice * len(self.bid_faces)

    def legal_bids(self, current: Bid | None, total_dice: int) -> list[Bid]:
        start = 0 if current is None else self.bid_index(current) + 1
        return [self.bid_from_index(i) for i in range(start, self.n_bids(total_dice))]

    def is_raise(self, new: Bid, current: Bid | None, total_dice: int) -> bool:
        if new.face not in self.bid_faces or not 1 <= new.quantity <= total_dice:
            return False
        return current is None or self.bid_index(new) > self.bid_index(current)

    def count_face(self, counts, face: int) -> int:
        """Number of dice counting towards ``face`` given a face-count vector (index 0 = face 1)."""
        c = int(counts[face - 1])
        if self.wild_ones and face != 1:
            c += int(counts[0])
        return c
