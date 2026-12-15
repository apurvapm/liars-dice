"""Solve heads-up 1-die Liar's Dice with CFR+ and evaluate every agent exactly.

Outputs (results/):
  cfr_convergence.csv   iteration, exploitability
  small_game.json       game value, exploitability + exact EV vs equilibrium for each agent,
                        equilibrium bluffing statistics, simulator cross-check
  cfr_strategy.npz      average strategy (mask -> [roll, action] probabilities)
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from liarsdice.agents import BayesianAgent, BinomialAgent, BluffingAgent, RandomAgent
from liarsdice.cfr import (CFRSolver, SmallGame, TabularAgent, exploitability, heads_up_value,
                           profile_value, strategy_from_agent)
from liarsdice.engine import play_game
from liarsdice.rules import CALL

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--faces", type=int, default=6)
    ap.add_argument("--sim-games", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    game = SmallGame(faces=args.faces)
    solver = CFRSolver(game)
    checkpoints = sorted({int(x) for x in np.unique(np.geomspace(1, args.iters, 25).round())})
    rows, t0 = [], time.time()
    for it in checkpoints:
        solver.iterate(it - solver.t)
        e = exploitability(game, solver.average_strategy())
        rows.append((it, e))
        print(f"iter {it:5d}  exploitability {e:.6f}  ({time.time() - t0:.0f}s)")
    with open(OUT / "cfr_convergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "exploitability"])
        w.writerows(rows)

    eq = solver.average_strategy()
    np.savez_compressed(OUT / "cfr_strategy.npz", **{str(k): v for k, v in eq.items()})
    value_p0 = profile_value(game, eq, eq)

    # Equilibrium behaviour at the opening: how often is the opening bid on a face we don't hold?
    open_acts = game.actions(0)
    open_s = eq[0]
    bluff_open = float(np.mean([sum(open_s[r, a] for a, act in enumerate(open_acts)
                                    if game.cfg.bid_from_index(act).face != r + 1)
                                for r in range(game.faces)]))
    # Response to an opening of "1 x f" when holding a different face: call frequency
    resp = []
    for f in range(game.faces):
        mask = 1 << game.cfg.bid_index(game.cfg.bid_from_index(f))
        s = eq[mask]
        resp.append(float(np.mean([s[r, 0] for r in range(game.faces) if r != f])))

    agents = {
        "Random": RandomAgent(),
        "Binomial-EV": BinomialAgent(),
        "Bayesian(beta=1)": BayesianAgent(1.0),
        "Bayesian(beta=3)": BayesianAgent(3.0),
        "Bluffer(eps=0.3)": BluffingAgent(0.3),
    }
    table = {"CFR+ equilibrium": {"exploitability": exploitability(game, eq), "ev_vs_equilibrium": 0.0}}
    for name, ag in agents.items():
        s = strategy_from_agent(game, ag)
        table[name] = {
            "exploitability": exploitability(game, s),
            "ev_vs_equilibrium": heads_up_value(game, s, eq),
        }
        print(f"{name:20s} exploitability {table[name]['exploitability']:.4f}  "
              f"EV vs CFR {table[name]['ev_vs_equilibrium']:+.4f}")

    # Cross-check the simulator against the exact tree evaluation.
    rng = np.random.default_rng(args.seed)
    cfr_agent = TabularAgent(game, eq)
    opp = BinomialAgent()
    exact = heads_up_value(game, eq, strategy_from_agent(game, opp))
    wins = 0
    for g in range(args.sim_games):
        seats = [cfr_agent, opp] if g % 2 == 0 else [opp, cfr_agent]
        wins += seats[play_game(game.cfg, seats, rng).winner] is cfr_agent
    p = wins / args.sim_games
    sim_ev = 2 * p - 1
    se = 2 * np.sqrt(p * (1 - p) / args.sim_games)
    print(f"Simulator check: exact EV {exact:+.4f}, simulated {sim_ev:+.4f} ± {1.96 * se:.4f}")

    json.dump({
        "faces": game.faces,
        "iterations": solver.t,
        "n_public_nodes": 1 << game.n_bids,
        "infosets_per_player": game.faces * (1 << game.n_bids) // 2,
        "game_value_for_opener": value_p0,
        "equilibrium_open_bluff_rate": bluff_open,
        "equilibrium_call_rate_vs_1xf_without_f": resp,
        "agents": table,
        "simulator_check": {"opponent": "Binomial-EV", "games": args.sim_games, "exact_ev": exact,
                            "simulated_ev": sim_ev, "ci95_halfwidth": 1.96 * se},
    }, open(OUT / "small_game.json", "w"), indent=2)


if __name__ == "__main__":
    main()
