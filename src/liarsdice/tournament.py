"""Backtest-style evaluation: seeded matches, confidence intervals, ratings."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from math import sqrt

import numpy as np

from . import agents as A
from .engine import play_game
from .rules import GameConfig

# Agents are described by picklable specs so matches can run in worker processes.
AgentSpec = tuple  # (class_name, kwargs)


def build(spec: AgentSpec):
    cls, kwargs = spec
    return getattr(A, cls)(**kwargs)


def label(spec: AgentSpec) -> str:
    return build(spec).name


def wilson_ci(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def _heads_up_job(args):
    cfg, spec_a, spec_b, n_games, seed = args
    rng = np.random.default_rng(seed)
    a, b = build(spec_a), build(spec_b)
    wins_a = 0
    for g in range(n_games):
        # alternate seats so neither agent always opens
        if g % 2 == 0:
            wins_a += play_game(cfg, [a, b], rng, starter=0).winner == 0
        else:
            wins_a += play_game(cfg, [b, a], rng, starter=0).winner == 1
    return wins_a


@dataclass
class RoundRobin:
    names: list[str]
    wins: np.ndarray   # wins[i, j] = games i won against j
    games: np.ndarray  # games[i, j] = games played between i and j

    def win_rate(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.games > 0, self.wins / self.games, np.nan)


def round_robin(cfg: GameConfig, specs: list[AgentSpec], n_games: int, seed: int = 0,
                workers: int = 4) -> RoundRobin:
    k = len(specs)
    pairs = list(combinations(range(k), 2))
    seeds = np.random.SeedSequence(seed).spawn(len(pairs))
    jobs = [(cfg, specs[i], specs[j], n_games, s) for (i, j), s in zip(pairs, seeds)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_heads_up_job, jobs))
    else:
        results = [_heads_up_job(j) for j in jobs]
    wins = np.zeros((k, k))
    games = np.zeros((k, k))
    for (i, j), w in zip(pairs, results):
        wins[i, j], wins[j, i] = w, n_games - w
        games[i, j] = games[j, i] = n_games
    return RoundRobin([label(s) for s in specs], wins, games)


def bradley_terry(wins: np.ndarray, iters: int = 2000, tol: float = 1e-10) -> np.ndarray:
    """MLE strengths for P(i beats j) = s_i / (s_i + s_j) via the MM algorithm (Hunter 2004).

    A tiny pseudo-count keeps strengths finite when an agent wins/loses every game.
    """
    w = wins + 0.5 * (wins + wins.T > 0)
    n = w + w.T
    s = np.ones(len(w))
    for _ in range(iters):
        denom = (n / (s[:, None] + s[None, :])).sum(axis=1)
        new = w.sum(axis=1) / denom
        new /= np.exp(np.log(new).mean())
        if np.max(np.abs(new - s)) < tol:
            s = new
            break
        s = new
    return s


def elo_from_strengths(s: np.ndarray, anchor: float = 1500.0) -> np.ndarray:
    e = 400 * np.log10(s)
    return e - e.mean() + anchor


def elo_bootstrap(rr: RoundRobin, n_boot: int = 1000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Point Elo plus a parametric-bootstrap 95% interval (resample each pairing's wins)."""
    rng = np.random.default_rng(seed)
    point = elo_from_strengths(bradley_terry(rr.wins))
    p = rr.win_rate()
    k = len(p)
    samples = np.empty((n_boot, k))
    for b in range(n_boot):
        w = np.zeros((k, k))
        for i, j in combinations(range(k), 2):
            n = int(rr.games[i, j])
            w[i, j] = rng.binomial(n, p[i, j])
            w[j, i] = n - w[i, j]
        samples[b] = elo_from_strengths(bradley_terry(w, iters=500, tol=1e-8))
    return point, np.percentile(samples, [2.5, 97.5], axis=0)


def _ffa_job(args):
    cfg, specs, n_games, seed, offset = args
    rng = np.random.default_rng(seed)
    agents = [build(s) for s in specs]
    k = len(specs)
    wins = np.zeros(k, dtype=int)
    for g in range(n_games):
        rot = (g + offset) % k   # rotate seating so every agent sits in every seat equally
        seating = [(rot + i) % k for i in range(k)]
        res = play_game(cfg, [agents[i] for i in seating], rng, starter=0)
        wins[seating[res.winner]] += 1
    return wins


def free_for_all(cfg: GameConfig, specs: list[AgentSpec], n_games: int, seed: int = 0,
                 workers: int = 4) -> np.ndarray:
    assert cfg.n_players == len(specs)
    per = n_games // workers
    seeds = np.random.SeedSequence(seed).spawn(workers)
    jobs = [(cfg, specs, per, s, w * per) for w, s in enumerate(seeds)]
    with ProcessPoolExecutor(workers) as ex:
        return sum(ex.map(_ffa_job, jobs))
