# Liar's Dice

A study of the bluffing game Liar's Dice (Perudo) using exact probability, game theory and opponent modelling. It covers:

* exact odds for any bid
* a Bayesian opponent model that infers hidden dice from the bids people make
* a CFR+ solver for the Nash equilibrium of the heads-up, one-die-each game
* exact exploitability numbers for every agent
* an agent that starts from the equilibrium, learns an opponent's habits during a match and exploits them without opening itself up too much
* seeded tournaments, with confidence intervals and Elo ratings

You can [play against the bots in your browser](docs/index.html). The page is served by GitHub Pages from `/docs`.

![demo](docs/screenshot.png)

## Rules

Perudo-style bidding, without wild ones, spot-on or palifico.

Each player hides *d* six-sided dice. A bid `q × f` says there are at least q dice showing face f on the whole table. Each new bid has to be strictly higher than the last one: either more dice (any face), or the same number of dice on a higher face. Instead of raising, the next player can call "liar". If the bid turns out to be true the caller loses a die, otherwise the bidder does. Whoever lost opens the next round, and the last player with dice left wins.

Without wild ones, every hidden die matches a given face independently with probability 1/6, so the number of unseen dice showing a face is exactly `Binomial(n_unseen, 1/6)`. Wild ones (p = 1/3, and ones can't be bid) can be switched on with `GameConfig(wild_ones=True)`.

Because of the raising rule, bids form a total order, so each bid can be stored as a single integer. That also means a betting history is just the set of bids made so far. This is what makes the heads-up one-die game small enough to solve exactly: 4,096 public states and about 12k information sets per player.

## Agents

All agents implement `policy(observation) -> {action: prob}`, so the same object can play in the simulator and also be tabulated for an exact best-response calculation.

| Agent | How it decides |
|---|---|
| Random | Picks uniformly between calling liar and the next 6 legal raises. |
| Binomial-EV | A one-step expected-value rule. Calling wins with probability `1 − P(current bid true)`, and raising to *r* wins with `P(r true)` if the next player calls. It takes whichever is larger, treating all unseen dice as uniform. |
| Bayesian(β) | Same rule, but `P(bid true)` comes from a posterior over each opponent's hand. The likelihood model assumes a player bids face *f* with probability proportional to `exp(β · dice of f held)`. The posterior is exact: it enumerates every hand an opponent could have (252 for 5d6) and convolves the per-opponent count distributions. With β = 0 it is identical to Binomial-EV, and there's a unit test for that. |
| Bluffer(ε) | Binomial-EV, except a fraction ε of its raises go on a random face. |
| CFR+ | The equilibrium strategy for the heads-up one-die game. |
| Safe exploiter | Heads-up one-die game only. Starts out playing CFR+, learns how often the opponent bluffs and calls, and moves towards a best response against them as far as its confidence and its winnings so far allow (see section 4). |

## Results

`make all` regenerates every number and figure here in about 25 minutes on 4 cores. Most of that (around 20 minutes) is the exploitation experiment. Everything is seeded.

### 1. Bid odds

![bid odds](results/bid_odds.png)

This is heads-up with 5 dice each. Every matching die in your own hand moves the 50% line over by roughly one in quantity. If you hold none of a face, a bid of "2 of that face" is already only about 20% likely.

### 2. Bayesian belief updating

![bayes update](results/bayes_update.png)

The opponent has five hidden dice. Every time they bid sixes, the posterior for how many sixes they hold moves to the right: the expected count is 0.83 under the prior, 1.58 after one bid and 2.18 after two. The Bayesian agent uses these posteriors to price bids instead of the uniform prior.

### 3. Solving the one-die game with CFR+

The solver is public-tree CFR+. Each iteration does one traversal that carries a vector of reach probabilities over each player's private roll, so all 6 information sets at a public state get updated together. It uses regret flooring, linear averaging and alternating updates. Exploitability drops well under the O(1/T) reference line and gets to 8 × 10⁻⁶ chips per game after 1,000 iterations, which takes about 2 minutes.

![convergence](results/cfr_convergence.png)

In the equilibrium, the opener usually bids its own face, but about 29% of opening bids are bluffs. With a roll of 2 to 6, the bluffs are cheap low bids (`1 × 1`, `1 × 2`). With a 1, the opener spreads its bluffs over higher faces. The responder plays an almost pure strategy: it calls any bid on a face higher than its own roll and any bid of quantity 2. Against lower faces it mostly keeps bidding, with one exception (holding a 2 against `1 × 1`). Going first is a disadvantage; the game value for the opener is −1/9.

![opening](results/eq_opening.png)
![response](results/eq_response.png)

Each agent's exploitability is computed exactly with a best-response traversal. Payoff is +1 for a win and −1 for a loss.

| Strategy | Exploitability | Expected payoff vs. equilibrium |
|---|---:|---:|
| CFR+ (1,000 iterations) | 0.000008 | 0 |
| Bayesian(β=1) | 0.1667 | −0.0095 |
| Binomial-EV | 0.1667 | −0.0874 |
| Bluffer(ε=0.3) | 0.2885 | −0.2208 |
| Random | 0.8144 | −0.7267 |

![exploitability](results/exploitability_vs_ev.png)

The Bayesian agent almost breaks even against the equilibrium, but it's deterministic, so an opponent who knows its rule takes 1/6 of a chip per game off it. Doing well against one fixed opponent says little about how a strategy holds up against one that adapts.

As a check on the simulator, CFR+ played Binomial-EV for 200,000 games and scored +0.0894 ± 0.0044, and the exact value from the game tree is +0.0874.

### 4. Exploiting opponents online in the one-die game

The equilibrium can't lose on average, but it doesn't take everything it could. Against the honest Binomial-EV player it wins 0.087 chips per game, while a best response to that player would win 0.167. The safe exploiter in `exploit.py` tries to close that gap during a match, without knowing the opponent beforehand and without throwing away the equilibrium's protection if its read turns out to be wrong.

#### Opponent model

Every one-die game ends with a challenge, so both dice get revealed and the model can line up each of the opponent's decisions with the roll they actually had. The model has two parts.

The first is a set of style rates with Beta priors. There are two bluff rates (how often an opening bid, or a later raise, names a face the opponent doesn't hold) and four call rates (how often they call liar, split by the bid's quantity and by whether they hold the bid face). The call rates work as the opponent's calling thresholds. Each prior is centred on the equilibrium's own rate, with 4 pseudo-observations. The model strategy is the equilibrium with each call probability, and each bluff/honest split, shifted by the log-odds ratio between that category's posterior and prior. With no data, the model is exactly the equilibrium.

The second part is per-situation counts: Dirichlet counts of the actions seen at each information set, using the style model as the prior mean with 3 pseudo-counts. These pick up habits the six rates can't describe, like exactly where an honest player stops calling.

All counts decay by 1% per game, which works out to a memory of roughly 100 games, so the model can keep up with an opponent who changes style.

#### Exploitation

Every 10 games the agent computes an exact best response to the model for both seats. In each game it plays that best response with probability λ and the equilibrium otherwise. Since the mixing happens per game, the worst-case loss is exactly λ times the best response's worst-case loss, which is computed with a second best-response traversal. λ is the smaller of two limits.

The confidence limit is `n / (n + 30)`, where *n* is the decayed number of games observed.

The safety limit is a "only risk what you've won" cap, based on the idea in Ganzfried & Sandholm's *Safe Opponent Exploitation*. The expected worst-case loss below the game value for the current seat (−1/9 as opener, +1/9 as responder) can't be more than the agent's running surplus over the game value plus a starting budget of 1 chip. If the opponent starts punishing the best response, the surplus shrinks and the agent drifts back towards the equilibrium.

#### Evaluation

Each match is 600 games with seats alternating, repeated over 12 seeds. Four learners are compared: the plain equilibrium, a pure best response to the current model (no mixing), confidence weighting only, and the full safe exploiter.

The opponents are the equilibrium itself, the honest Binomial-EV player, Bayesian(β=1), a heavy bluffer (ε = 0.5), a switcher that alternates between honest and bluffing play every 150 games, and a counter-exploiter. The counter-exploiter is there as a stress test. It plays honestly for 150 games to bait the learner into exploiting it, then switches to an exact best response against the learner's current strategy, updated every 10 games. It can read the learner's internal state, so no real opponent could do better against it.

The payoffs below are the exact expected payoff of the strategy used in each game against the opponent's real strategy, which takes the luck of individual games out of the numbers.

![exploitation curves](results/exploit_curves.png)

Expected payoff per game over the full 600-game match (mean of 12 matches, ± is a 95% interval across matches):

| Opponent | CFR+ equilibrium | Pure best response | Confidence-weighted | Safe exploiter | Best response to true opponent |
|---|---:|---:|---:|---:|---:|
| Equilibrium | 0.000 | −0.006 ± 0.002 | −0.004 ± 0.001 | −0.002 ± 0.001 | 0.000 |
| Honest (Binomial-EV) | 0.087 | 0.153 ± 0.004 | 0.138 ± 0.002 | 0.139 ± 0.002 | 0.167 |
| Bayesian(β=1) | 0.009 | 0.148 ± 0.009 | 0.115 ± 0.008 | 0.098 ± 0.019 | 0.167 |
| Bluffer(ε=0.5) | 0.318 | 0.328 ± 0.015 | 0.322 ± 0.009 | 0.322 ± 0.008 | 0.381 |
| Switcher (honest ↔ bluffer) | 0.203 | 0.229 ± 0.007 | 0.223 ± 0.004 | 0.223 ± 0.003 | 0.274 |
| Counter-exploiter | 0.022 | −0.067 ± 0.004 | −0.039 ± 0.004 | −0.005 ± 0.012 | n/a |

Against fixed opponents that are easy to read, exploiting them pays off. Against the honest player, the safe exploiter goes from 0.087 to about 0.15 chips per game by the last third of the match, close to the 0.167 ceiling. Against Bayesian(β=1), which nearly breaks even with the equilibrium, it gets to 0.12. The pure best response learns fastest in these matchups since nothing punishes it for committing early.

Bluffers turned out to be hard to exploit any further. Random bluffs are scattered over lots of situations, so the per-situation counts fill up slowly, and the equilibrium already punishes random bluffing heavily. The gain is small (0.318 to 0.322).

The model does keep up with style switches. With decaying counts it re-learns within about 30 games of each switch, and every learner beats the equilibrium against the switcher.

The safety cap is what matters against an opponent who adapts. After the counter-exploiter turns, the pure best response loses about 0.10 chips per game for the rest of the match, and confidence weighting alone still loses 0.07. The cap pulls λ back towards zero as the surplus gets used up. Over the last third of the match the safe exploiter loses 0.018 chips per game (compared to 0.10 for the pure best response), and −0.005 per game over the whole match. Against the equilibrium itself, every learner loses a little by chasing noise, and the safe exploiter loses the least (0.002 chips per game).

![lambda](results/exploit_lambda.png)

The price of the safety cap is speed. Against opponents that don't change, the safe exploiter commits more slowly than the pure best response and gives up 0.01 to 0.05 chips per game. The equilibrium is still the only strategy here with a worst-case guarantee in every game. The safe exploiter's guarantee is weaker: it only stakes what it has already won plus the 1-chip budget. The surplus is measured from actual results, though, so a lucky run also counts as winnings it can risk, and the bound only holds approximately. The worst of the 12 counter-exploiter matches averaged −0.037 chips per game.

### 5. The full game with 5 dice each

For the heads-up round robin, each pairing plays 2,000 games with seats alternating. Ratings come from a Bradley–Terry maximum-likelihood fit (MM algorithm), with 95% CIs from a 1,000-sample parametric bootstrap.

![elo](results/elo.png)
![matrix](results/win_matrix.png)

A 4-player free-for-all was also run over 4,000 games with seats rotated. If all agents were equal, each would win 25%.

| Agent | Win share | 95% Wilson CI |
|---|---:|---|
| Bayesian(β=1) | 0.806 | [0.793, 0.818] |
| Bluffer(ε=0.3) | 0.121 | [0.112, 0.132] |
| Binomial-EV | 0.073 | [0.065, 0.081] |
| Random | 0.000 | [0.000, 0.001] |

### 6. How much to trust what opponents bid

![beta sweep](results/beta_sweep.png)

Against Binomial-EV, the win rate goes from 46.6% at β = 0 up to about 86% for β ≥ 1. The β = 0 result isn't statistically different from 50%, which is expected since β = 0 is the same agent as Binomial-EV.

Against Bayesian(β=1), the curve peaks around β ≈ 2 (56.7%) and falls back to about 51% at β = 5. Trusting bids too much ends up costing more than it gains.

Random bluffing (ε = 0.3) doesn't fool the Bayesian reader at all: the Bluffer loses about 87% of its games against it. The solved game tells the same story. Bluffs only pay when they're balanced at the right frequency, not when they're just noise.

## Repository layout

```
src/liarsdice/
  rules.py        ruleset, total order on bids, legality
  probability.py  exact binomial bid odds
  engine.py       dealing, turns, challenges, elimination
  agents.py       Random, Binomial-EV, Bayesian(β), Bluffer
  cfr.py          public-tree CFR+, best response, exploitability, exact expected value
  exploit.py      opponent model (Beta style rates + per-situation counts), safe exploiting agent
  tournament.py   seeded parallel matches, Wilson CI, Bradley–Terry / Elo, bootstrap
scripts/          solve_small_game.py, run_exploitation.py, run_tournament.py, make_plots.py, export_strategy.py
tests/            unit tests (odds vs Monte Carlo, Bayes(β=0) = Binomial, CFR convergence, ...)
results/          generated JSON / CSV / PNG
docs/             browser demo (static HTML + JS, no build step)
```

## Running it

```bash
pip install -r requirements.txt
make test         # unit tests
make all          # tests, solve, tournament, plots
```

To host the demo, open the repository's Settings → Pages, pick "Deploy from a branch" and select `main` and `/docs`. It's plain HTML and JavaScript, so you can also just open it from disk.

## Possible extensions

* Monte Carlo CFR or abstraction, to solve bigger games like 2 vs 2 dice.
* Fitting β by maximum likelihood from showdowns, where all the dice are revealed.
* Safe exploitation in the full game, where showdowns only reveal some of the dice.
* Opponents that actually learn from play, instead of the oracle counter-exploiter used here.
* Wild ones and spot-on. The probability code already handles wild ones.
