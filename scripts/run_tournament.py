"""Full-game evaluation (5 dice each, no wilds).

1. Heads-up round robin with alternating seats  -> win-rate matrix with Wilson CIs,
   Bradley-Terry Elo with parametric-bootstrap CIs.
2. 4-player free-for-all with seat rotation      -> win share vs the 25% null.
3. Belief-strength sweep: Bayesian(beta) against fixed opponents, showing the value
   of opponent modelling and its fragility under model misspecification (bluffers).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from liarsdice.rules import GameConfig
from liarsdice.tournament import (elo_bootstrap, free_for_all, label, round_robin, wilson_ci,
                                  _heads_up_job)

OUT = Path(__file__).resolve().parents[1] / "results"

SPECS = [
    ("RandomAgent", {}),
    ("BinomialAgent", {}),
    ("BluffingAgent", {"eps": 0.3}),
    ("BayesianAgent", {"beta": 0.5}),
    ("BayesianAgent", {"beta": 1.0}),
    ("BayesianAgent", {"beta": 2.0}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2000, help="games per heads-up pairing")
    ap.add_argument("--ffa-games", type=int, default=4000)
    ap.add_argument("--sweep-games", type=int, default=2000)
    ap.add_argument("--dice", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    out = {}

    # 1. heads-up round robin
    cfg = GameConfig(n_players=2, dice_per_player=args.dice)
    rr = round_robin(cfg, SPECS, args.games, seed=args.seed, workers=args.workers)
    elo, elo_ci = elo_bootstrap(rr, n_boot=1000, seed=args.seed)
    wr = rr.win_rate()
    out["heads_up"] = {
        "games_per_pair": args.games, "names": rr.names, "wins": rr.wins.tolist(),
        "win_rate": np.nan_to_num(wr, nan=-1).tolist(),
        "elo": elo.tolist(), "elo_ci95": elo_ci.T.tolist(),
    }
    print("Heads-up win rate (row vs column):")
    print(" " * 20 + "".join(f"{n[:10]:>11s}" for n in rr.names))
    for i, n in enumerate(rr.names):
        print(f"{n:20s}" + "".join("        -- " if i == j else f"{wr[i, j]:11.3f}" for j in range(len(rr.names))))
    for i in np.argsort(-elo):
        print(f"  Elo {rr.names[i]:20s} {elo[i]:7.0f}  [{elo_ci[0, i]:.0f}, {elo_ci[1, i]:.0f}]")

    # 2. four-player free-for-all
    ffa_specs = [("RandomAgent", {}), ("BinomialAgent", {}), ("BluffingAgent", {"eps": 0.3}),
                 ("BayesianAgent", {"beta": 1.0})]
    cfg4 = GameConfig(n_players=4, dice_per_player=args.dice)
    wins = free_for_all(cfg4, ffa_specs, args.ffa_games, seed=args.seed + 1, workers=args.workers)
    n = int(wins.sum())
    out["ffa"] = {"games": n, "names": [label(s) for s in ffa_specs], "wins": wins.tolist(),
                  "ci95": [wilson_ci(w, n) for w in wins]}
    print("4-player FFA win share:")
    for s, w in zip(ffa_specs, wins):
        lo, hi = wilson_ci(w, n)
        print(f"  {label(s):20s} {w / n:.3f}  [{lo:.3f}, {hi:.3f}]")

    # 3. beta sweep
    betas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    opponents = [("BinomialAgent", {}), ("BluffingAgent", {"eps": 0.3}), ("BayesianAgent", {"beta": 1.0})]
    seeds = np.random.SeedSequence(args.seed + 2).spawn(len(betas) * len(opponents))
    jobs, keys = [], []
    for bi, b in enumerate(betas):
        for oi, o in enumerate(opponents):
            jobs.append((cfg, ("BayesianAgent", {"beta": b}), o, args.sweep_games, seeds[bi * len(opponents) + oi]))
            keys.append((b, label(o)))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(_heads_up_job, jobs))
    sweep = {}
    for (b, o), w in zip(keys, res):
        lo, hi = wilson_ci(w, args.sweep_games)
        sweep.setdefault(o, []).append({"beta": b, "win_rate": w / args.sweep_games, "ci95": [lo, hi]})
    out["beta_sweep"] = {"games": args.sweep_games, "results": sweep}
    for o, rows in sweep.items():
        print(f"Bayesian(beta) vs {o}: " + ", ".join(f"{r['beta']:g}:{r['win_rate']:.3f}" for r in rows))

    json.dump(out, open(OUT / "tournament.json", "w"), indent=2)


if __name__ == "__main__":
    main()
