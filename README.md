# Liar's Dice: probability, Bayesian inference and equilibrium play

This project models the bluffing game **Liar's Dice (Perudo)** end to end. It has five parts:

* exact bid odds;
* a Bayesian opponent model that infers hidden dice from bids;
* a CFR+ solver that finds the Nash equilibrium of the heads-up one-die game;
* exact exploitability measurements for every agent;
* seeded tournaments analysed with confidence intervals and Elo ratings.

**▶ [Play against the bots in your browser](docs/index.html)** (served by GitHub Pages from `/docs`)

![demo](docs/screenshot.png)

## Rules

The rules are **Perudo-style bidding, with no wild ones, no spot-on and no palifico**.

* Each player hides *d* six-sided dice. A bid `q × f` claims that *at least q dice on the whole table show face f*.
* A raise must be strictly higher: either more dice (any face), or the same quantity on a higher face. This gives a **total order on bids**, so every bid is a single integer index.
* The next player can call **Liar** instead of raising. If the bid is true the caller loses a die, otherwise the bidder does. The loser opens the next round, and the last player with dice wins.

With no wild ones, each hidden die matches a face independently with p = 1/6, so the count of a face among unseen dice is exactly `Binomial(n_unseen, 1/6)`. Wild ones (p = 1/3, ones not biddable) are available with `GameConfig(wild_ones=True)`. Because bids are totally ordered, a betting history is just the *set* of bids made. That makes the heads-up one-die game small enough to solve exactly: 4,096 public states and about 12k information sets per player.

## Agents

Every agent exposes `policy(observation) -> {action: prob}`. The same object can therefore be played in the simulator and also tabulated for an exact best-response calculation.

| Agent | How it decides |
|---|---|
| **Random** | Uniform over Liar and the next 6 legal raises. |
| **Binomial-EV** | A myopic expected-value rule. Calling wins with probability `1 − P(current bid true)`. Raising to *r* wins with `P(r true)` if the next player calls. The agent takes the larger. Unseen dice are treated as uniform. |
| **Bayesian(β)** | The same rule, but `P(bid true)` comes from a posterior over each opponent's hand. The likelihood model is that a player bids face *f* with probability `∝ exp(β · dice of f held)`. The posterior is computed **exactly** by enumerating all hands an opponent could hold (252 for 5d6) and convolving the per-opponent count distributions. β = 0 reduces exactly to Binomial-EV, which is unit-tested. |
| **Bluffer(ε)** | Binomial-EV, but a fraction ε of its raises go on a random face. |
| **CFR+** | The equilibrium strategy of the heads-up one-die game. |

## Results

`make all` reproduces every number and figure in about 4 minutes on 4 cores. All runs are seeded.

### 1. Bid odds

![bid odds](results/bid_odds.png)

Heads-up with 5 dice each. Each matching die you hold shifts the 50% line by about one quantity. Holding none of a face, "2 of that face" is already only a 20% proposition.

### 2. Bayesian belief updating

![bayes update](results/bayes_update.png)

Here the opponent holds five hidden dice. Each time they bid sixes, the posterior on how many sixes they hold shifts right. The expected count goes from 0.83 under the prior to 1.58 after one bid and 2.18 after two. The Bayesian agent prices every bid from these posteriors rather than from the uniform prior.

### 3. Equilibrium of the one-die game (CFR+)

The solver uses **public-tree CFR+**. One traversal per iteration carries a vector of reach probabilities over each player's private roll, which updates all 6 information sets at a public state at once. It uses regret flooring, linear averaging and alternating updates. Exploitability falls well below the O(1/T) reference line, reaching **8 × 10⁻⁶ chips per game after 1,000 iterations** (about 2 minutes).

![convergence](results/cfr_convergence.png)

**Equilibrium strategy.** The opener bids its own face most of the time, but **about 29% of opening bids are bluffs**. With rolls 2 to 6, the bluffs are cheap low bids (`1 × 1`, `1 × 2`). Holding a 1, the opener spreads its bluffs across higher faces. The responder's policy is almost pure. It calls any bid on a face higher than its own roll and any quantity-2 bid. Against lower faces it usually keeps bidding (rolled 2 against `1 × 1` is the exception). The player who bids first is at a disadvantage, with a **game value of −1/9**.

![opening](results/eq_opening.png)
![response](results/eq_response.png)

**Exploitability of each agent**, computed exactly with a best-response traversal. The payoff is +1 for a win and −1 for a loss.

| Strategy | Exploitability | Expected payoff vs. equilibrium |
|---|---:|---:|
| CFR+ (1,000 iterations) | **0.000008** | 0 |
| Bayesian(β=1) | 0.1667 | −0.0095 |
| Binomial-EV | 0.1667 | −0.0874 |
| Bluffer(ε=0.3) | 0.2885 | −0.2208 |
| Random | 0.8144 | −0.7267 |

![exploitability](results/exploitability_vs_ev.png)

The Bayesian agent nearly breaks even against the equilibrium. Because it is deterministic, though, an opponent who knows its rule wins **1/6 chip per game** from it. A strong expected payoff against one opponent doesn't make a strategy robust to an adaptive one.

**Simulator check:** over 200,000 simulated games, CFR+ vs. Binomial-EV scored **+0.0894 ± 0.0044**, against an exact game-tree value of **+0.0874**.

### 4. Full game: 5 dice each

**Heads-up round robin.** Each pairing plays 2,000 games with alternating seats. Ratings come from a Bradley–Terry MLE (MM algorithm), with 95% CIs from a 1,000-sample parametric bootstrap.

![elo](results/elo.png)
![matrix](results/win_matrix.png)

**4-player free-for-all** (4,000 games, seats rotated, null hypothesis 25%):

| Agent | Win share | 95% Wilson CI |
|---|---:|---|
| Bayesian(β=1) | 0.806 | [0.793, 0.818] |
| Bluffer(ε=0.3) | 0.121 | [0.112, 0.132] |
| Binomial-EV | 0.073 | [0.065, 0.081] |
| Random | 0.000 | [0.000, 0.001] |

### 5. How much to trust opponents' bids

![beta sweep](results/beta_sweep.png)

* **Against Binomial-EV**, win rate rises from 46.6% at β = 0 to about 86% at β ≥ 1. The β = 0 point is statistically indistinguishable from 50%, as it should be, because β = 0 *is* Binomial-EV.
* **Against Bayesian(β=1)**, the curve peaks near β ≈ 2 (56.7%) and falls back to about 51% at β = 5. Over-trusting bids eventually costs more than it gains.
* **Random bluffing (ε = 0.3) doesn't fool the Bayesian reader:** Bluffer loses about 87% of its games to it. In the solved game, bluffs pay only when they are balanced at the equilibrium frequency, not when they are noise.

## Repository layout

```
src/liarsdice/
  rules.py        ruleset, total order on bids, legality
  probability.py  exact binomial bid odds
  engine.py       dealing, turns, challenges, elimination
  agents.py       Random, Binomial-EV, Bayesian(β), Bluffer
  cfr.py          public-tree CFR+, best response, exploitability, exact expected value
  tournament.py   seeded parallel matches, Wilson CI, Bradley–Terry / Elo, bootstrap
scripts/          solve_small_game.py, run_tournament.py, make_plots.py, export_strategy.py
tests/            unit tests (odds vs Monte Carlo, Bayes(β=0) = Binomial, CFR convergence, ...)
results/          generated JSON / CSV / PNG
docs/             browser demo (static HTML + JS, no build step)
```

## Running

```bash
pip install -r requirements.txt
make test         # unit tests
make all          # tests, solve, tournament, plots
```

To publish the demo, go to the repository's **Settings → Pages**, choose *Deploy from a branch*, and select `main` and `/docs`. The page is plain HTML and JavaScript, so it also opens directly from disk.

## Possible extensions

* Monte Carlo CFR or abstraction to solve larger games (2 vs 2 dice).
* Fitting β by maximum likelihood from showdowns, where all dice are revealed.
* A best-response agent that exploits a fitted opponent model in the full game.
* Wild ones and spot-on (the probability layer already supports wild ones).
