"""Make the README figures from results/."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from liarsdice.probability import binom_tail

R = Path(__file__).resolve().parents[1] / "results"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "figure.dpi": 130, "axes.titleweight": "bold", "axes.titlesize": 11,
})


def bid_odds():
    n_unseen = 5
    fig, ax = plt.subplots(figsize=(6, 3.6))
    q = np.arange(1, 11)
    for k, c in zip(range(3), SERIES):
        p = [binom_tail(n_unseen, 1 / 6, x - k) for x in q]
        ax.plot(q, p, "-o", color=c, ms=5, label=f"I hold {k}")
    ax.axhline(0.5, color=TEXT2, lw=1, ls="--")
    ax.set(xlabel="Bid quantity q (of one face)", ylabel="P(bid is true)",
           title="Heads-up, 5 dice each: odds a bid is true given my matching dice")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(R / "bid_odds.png")


def convergence():
    rows = list(csv.DictReader(open(R / "cfr_convergence.csv")))
    t = np.array([float(r["iteration"]) for r in rows])
    e = np.array([float(r["exploitability"]) for r in rows])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.loglog(t, e, "-o", color=SERIES[0], ms=4)
    ref = e[len(e) // 3] * t[len(t) // 3] / t
    ax.loglog(t, ref, "--", color=TEXT2, lw=1)
    ax.annotate("O(1/T) reference", (t[-4], ref[-4]), xytext=(-10, 8), textcoords="offset points", color=TEXT2, ha="right")
    ax.set(xlabel="CFR+ iterations", ylabel="Exploitability (chips / game)",
           title="CFR+ convergence: heads-up, 1 die each, d6")
    fig.tight_layout()
    fig.savefig(R / "cfr_convergence.png")


def tournament():
    d = json.load(open(R / "tournament.json"))
    hu = d["heads_up"]
    names, elo, ci = hu["names"], np.array(hu["elo"]), np.array(hu["elo_ci95"])
    order = np.argsort(elo)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    y = np.arange(len(names))
    ax.errorbar(elo[order], y, xerr=[elo[order] - ci[order, 0], ci[order, 1] - elo[order]],
                fmt="o", color=SERIES[0], ms=8, capsize=4, lw=2)
    for yi, i in zip(y, order):
        ax.annotate(f"  {elo[i]:.0f}", (ci[i, 1], yi), xytext=(0, 0), textcoords="offset points", ha="left", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, [names[i] for i in order])
    ax.set_xlim(right=ci[:, 1].max() + 150)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Bradley-Terry Elo (95% bootstrap CI)", title=f"Heads-up round robin, 5 dice each ({hu['games_per_pair']} games/pair)")
    fig.tight_layout()
    fig.savefig(R / "elo.png")

    wr = np.array(hu["win_rate"], dtype=float)
    wr[wr < 0] = np.nan
    cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#ededed", "#257de0"])
    fig, ax = plt.subplots(figsize=(6.6, 5))
    im = ax.imshow(wr, cmap=cmap, vmin=0, vmax=1)
    short = [n.replace("Bayesian", "Bayes").replace("(eps=0.3)", "") for n in names]
    ax.set_xticks(range(len(names)), short, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), short)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            if not np.isnan(wr[i, j]):
                ax.text(j, i, f"{wr[i, j]:.2f}", ha="center", va="center", fontsize=8, color=TEXT)
    fig.colorbar(im, ax=ax, label="Row agent win rate", shrink=0.8)
    ax.set_title("Head-to-head win rate (row vs column)")
    fig.tight_layout()
    fig.savefig(R / "win_matrix.png")

    sw = d["beta_sweep"]["results"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for (opp, rows), c in zip(sw.items(), SERIES):
        b = np.array([r["beta"] for r in rows])
        w = np.array([r["win_rate"] for r in rows])
        lo = np.array([r["ci95"][0] for r in rows])
        hi = np.array([r["ci95"][1] for r in rows])
        ax.fill_between(b, lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(b, w, "-o", color=c, ms=5, label=f"vs {opp}")
    ax.axhline(0.5, color=TEXT2, lw=1, ls="--")
    ax.set(xlabel="Belief strength beta (0 = ignore opponents' bids)", ylabel="Win rate (95% CI)",
           title="Value of reading opponents' bids")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(R / "beta_sweep.png")


SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])


def _heat(ax, M, xt, yt, fmt="{:.2f}"):
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(xt)), xt)
    ax.set_yticks(range(len(yt)), yt)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= 0.005:
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > 0.55 else TEXT)
    return im


def equilibrium():
    from liarsdice.cfr import SmallGame
    from liarsdice.rules import CALL
    g = SmallGame(6)
    z = np.load(R / "cfr_strategy.npz")
    eq = {int(k): z[k] for k in z.files}
    bids = [str(g.cfg.bid_from_index(i)) for i in range(g.n_bids)]

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    im = _heat(ax, eq[0], bids, [f"rolled {r}" for r in range(1, 7)])
    ax.set(xlabel="Opening bid (quantity x face)", title="Equilibrium opening bids: P(bid | my roll)")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(R / "eq_opening.png")

    # responder: call probability after each possible opening bid
    M = np.zeros((6, g.n_bids))
    for b in range(g.n_bids):
        mask = 1 << b
        acts = g.actions(mask)
        M[:, b] = eq[mask][:, acts.index(CALL)]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    im = _heat(ax, M, bids, [f"rolled {r}" for r in range(1, 7)])
    ax.set(xlabel="Opponent's opening bid", title="Equilibrium response: P(call liar | opening bid, my roll)")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(R / "eq_response.png")


def exploit_scatter():
    d = json.load(open(R / "small_game.json"))["agents"]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    names = list(d)
    x = np.array([d[n]["ev_vs_equilibrium"] for n in names])
    y = np.array([d[n]["exploitability"] for n in names])
    ax.scatter(x, y, s=70, color=SERIES[0], edgecolor="white", linewidth=2, zorder=3)
    pretty = {"Bayesian(beta=1)": None, "Bayesian(beta=3)": "Bayesian (beta = 1 or 3)"}
    offsets = {"Binomial-EV": (-6, -16), "Bayesian(beta=3)": (-4, 40), "CFR+ equilibrium": (-10, -3)}
    for n, xi, yi in zip(names, x, y):
        lab = pretty.get(n, n)
        if lab is None:          # beta=1 and beta=3 give the identical 1-die strategy
            continue
        dx, dy = offsets.get(n, (-8, 6))
        ax.annotate(lab, (xi, yi), xytext=(dx, dy), textcoords="offset points", ha="right", color=TEXT, fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8) if n.startswith("Bayesian") else None)
    ax.set_xlim(-0.85, 0.12)
    ax.set_ylim(-0.05, 0.95)
    ax.set(xlabel="Expected payoff vs equilibrium (chips/game)",
           ylabel="Exploitability (chips/game)",
           title="Heads-up 1-die game: performance vs robustness")
    fig.tight_layout()
    fig.savefig(R / "exploitability_vs_ev.png")


def bayes_update():
    from liarsdice.agents import BayesianAgent, matching
    from liarsdice.engine import Observation
    from liarsdice.rules import Bid, GameConfig
    cfg = GameConfig(2, 5)
    own = np.array([1, 1, 1, 1, 1, 0])
    agent = BayesianAgent(1.0)
    cases = [("Prior (no bids yet)", []),
             ("Opponent bid 6s once", [(1, Bid(1, 6))]),
             ("Opponent bid 6s twice", [(1, Bid(1, 6)), (0, Bid(2, 2)), (1, Bid(2, 6))])]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    width = 0.26
    k = np.arange(6)
    for c, ((lab, hist), col) in enumerate(zip(cases, SERIES)):
        obs = Observation(0, own, (5, 5), hist, cfg)
        H, w = agent.posterior_weights(obs, 1)
        dist = np.bincount(matching(H, 6, cfg), weights=w, minlength=6)
        ax.bar(k + (c - 1) * width, dist, width - 0.03, color=col, label=f"{lab}  (E = {dist @ k:.2f})")
    ax.set_xticks(k)
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="Number of 6s in opponent's 5 hidden dice", ylabel="Probability",
           title="Bayesian update (beta = 1): what the opponent's bids reveal")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(R / "bayes_update.png")


MODE_STYLE = {
    "equilibrium": ("CFR+ equilibrium", TEXT2),
    "pure_br": ("Pure best response", SERIES[1]),
    "confidence": ("Confidence-weighted BR", SERIES[3]),
    "safe": ("Safe exploiter", SERIES[0]),
}


def _smooth(x, k=25):
    x = np.asarray(x)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def _pairs(x):
    """Average pairs of games so each point covers both seats."""
    x = np.asarray(x)
    return x[: len(x) // 2 * 2].reshape(-1, 2).mean(1)


def exploitation():
    d = json.load(open(R / "exploitation.json"))
    curves, oracle, P = d["curves"], d["oracle_best_response"], d["switch_period"]
    opps = list(curves)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for ax, o in zip(axes.flat, opps):
        for m, (lab, col) in MODE_STYLE.items():
            y = _smooth(_pairs(curves[o][m]["expected"]), 10)
            ax.plot(2 * np.arange(1, len(y) + 1), y, color=col, lw=1.8 if m == "safe" else 1.4, label=lab,
                    zorder=3 if m == "safe" else 2)
        if oracle.get(o) is not None and o != "Switcher":
            ax.axhline(oracle[o], color=TEXT, lw=1, ls=":", label="Best response to true opponent")
        if o in ("Switcher", "Counter-exploiter"):
            n = len(curves[o]["safe"]["expected"])
            for x in range(P, n, P if o == "Switcher" else n):
                ax.axvline(x, color=TEXT2, lw=0.8, ls="--")
        ax.axhline(0, color=TEXT2, lw=0.6)
        ax.set_title(o)
    for ax in axes[1]:
        ax.set_xlabel("Game in match")
    for ax in axes[:, 0]:
        ax.set_ylabel("Expected payoff / game")
    h, l = axes.flat[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(f"Online exploitation, heads-up 1-die game (mean of {d['seeds']} matches, seat-averaged, 20-game moving average)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(R / "exploit_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, o in zip(axes, ["Switcher", "Counter-exploiter"]):
        for m in ("confidence", "safe"):
            lab, col = MODE_STYLE[m]
            y = _smooth(_pairs(curves[o][m]["lam"]), 5)
            ax.plot(2 * np.arange(1, len(y) + 1), y, color=col, label=lab)
        n = len(curves[o]["safe"]["lam"])
        for x in range(P, n, P if o == "Switcher" else n):
            ax.axvline(x, color=TEXT2, lw=0.8, ls="--")
        ax.set(xlabel="Game in match", title=o, ylim=(0, 1))
    axes[0].set_ylabel("Weight on best response (lambda)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(R / "exploit_lambda.png")


if __name__ == "__main__":
    exploitation()
    equilibrium()
    exploit_scatter()
    bayes_update()
    bid_odds()
    convergence()
    tournament()
