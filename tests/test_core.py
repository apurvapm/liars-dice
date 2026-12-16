import numpy as np
import pytest

from liarsdice.agents import BayesianAgent, BinomialAgent, BluffingAgent, RandomAgent, hand_space
from liarsdice.cfr import CFRSolver, SmallGame, exploitability, profile_value, strategy_from_agent
from liarsdice.engine import Observation, play_game
from liarsdice.probability import binom_tail, bid_truth_prob, breakeven_quantity
from liarsdice.rules import CALL, Bid, GameConfig
from liarsdice.tournament import bradley_terry, wilson_ci


def test_bid_order_is_total_and_indexed():
    cfg = GameConfig()
    bids = [cfg.bid_from_index(i) for i in range(cfg.n_bids(10))]
    assert bids[0] == Bid(1, 1) and bids[6] == Bid(2, 1)
    assert all(cfg.bid_index(b) == i for i, b in enumerate(bids))
    assert cfg.is_raise(Bid(2, 3), Bid(2, 2), 10) and not cfg.is_raise(Bid(2, 2), Bid(2, 3), 10)
    assert cfg.is_raise(Bid(3, 1), Bid(2, 6), 10)


def test_wild_ones_cannot_be_bid_and_count_double():
    cfg = GameConfig(wild_ones=True)
    assert 1 not in cfg.bid_faces and cfg.match_prob == pytest.approx(1 / 3)
    counts = np.array([2, 0, 1, 0, 0, 0])
    assert cfg.count_face(counts, 3) == 3


def test_binomial_tail_matches_monte_carlo():
    rng = np.random.default_rng(0)
    x = rng.binomial(10, 1 / 6, size=400_000)
    for k in range(5):
        assert binom_tail(10, 1 / 6, k) == pytest.approx((x >= k).mean(), abs=3e-3)
    assert binom_tail(5, 0.3, 0) == 1.0 and binom_tail(5, 0.3, 6) == 0.0


def test_bid_truth_prob_uses_own_dice():
    cfg = GameConfig()
    own = np.array([0, 0, 2, 0, 0, 0])
    assert bid_truth_prob(Bid(2, 3), own, 5, cfg) == 1.0
    assert bid_truth_prob(Bid(3, 3), own, 5, cfg) == pytest.approx(1 - (5 / 6) ** 5)
    # with 10 unseen dice and none held, expected count is 10/6 -> median 1 or 2
    assert breakeven_quantity(10, 0, cfg) in (1, 2)


def test_hand_space_is_a_distribution():
    H, logp = hand_space(5, 6)
    assert len(H) == 252 and (H.sum(1) == 5).all()
    assert np.exp(logp).sum() == pytest.approx(1.0)


def test_bayesian_with_beta_zero_equals_binomial():
    cfg = GameConfig(n_players=3, dice_per_player=3)
    rng = np.random.default_rng(1)
    for _ in range(20):
        own = np.bincount(rng.integers(0, 6, 3), minlength=6)
        hist = [(1, Bid(2, 4)), (2, Bid(3, 2))]
        obs = Observation(0, own, (3, 3, 3), hist, cfg)
        bids = obs.legal_bids()[:15]
        np.testing.assert_allclose(BayesianAgent(0.0).truth_probs(obs, bids),
                                   BinomialAgent().truth_probs(obs, bids), atol=1e-12)


def test_bayesian_update_raises_belief_in_bid_face():
    cfg = GameConfig(n_players=2, dice_per_player=5)
    own = np.array([1, 1, 1, 1, 1, 0])
    obs = Observation(0, own, (5, 5), [(1, Bid(2, 6))], cfg)
    p_bayes = BayesianAgent(2.0).truth_probs(obs, [Bid(2, 6)])[0]
    p_naive = BinomialAgent().truth_probs(obs, [Bid(2, 6)])[0]
    assert p_bayes > p_naive


@pytest.mark.parametrize("agent", [RandomAgent(), BinomialAgent(), BayesianAgent(1.0), BluffingAgent(0.3)])
def test_policies_are_legal_distributions(agent):
    cfg = GameConfig(n_players=3, dice_per_player=2)
    obs = Observation(1, np.array([1, 0, 0, 0, 1, 0]), (2, 2, 2), [(0, Bid(2, 5))], cfg)
    pol = agent.policy(obs)
    assert sum(pol.values()) == pytest.approx(1.0)
    for a in pol:
        assert a == CALL or cfg.is_raise(a, Bid(2, 5), 6)


def test_games_terminate_with_single_winner():
    rng = np.random.default_rng(3)
    cfg = GameConfig(n_players=4, dice_per_player=3)
    agents = [RandomAgent(), BinomialAgent(), BayesianAgent(1.0), BluffingAgent()]
    for _ in range(20):
        res = play_game(cfg, agents, rng, keep_log=True)
        assert 0 <= res.winner < 4
        # every round removes exactly one die; the winner keeps between 1 and 3
        assert 3 * 3 <= len(res.rounds) <= 3 * 4 - 1


def test_cfr_converges_and_game_is_zero_sum():
    g = SmallGame(faces=3)
    s = CFRSolver(g)
    s.iterate(200)
    eq = s.average_strategy()
    assert exploitability(g, eq) < 1e-3
    uni = {}
    assert exploitability(g, uni) > 0.1                       # uniform random is exploitable
    v = profile_value(g, eq, eq)
    assert -1 <= v <= 1


def test_heuristic_strategy_table_rows_sum_to_one():
    g = SmallGame(faces=3)
    tab = strategy_from_agent(g, BinomialAgent())
    assert all(np.allclose(t.sum(1), 1) for t in tab.values())


def test_stats_helpers():
    lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.19, abs=0.01)
    # a dominates b dominates c -> strengths ordered
    w = np.array([[0, 70, 90], [30, 0, 70], [10, 30, 0]], dtype=float)
    s = bradley_terry(w)
    assert s[0] > s[1] > s[2]


# --- online exploitation -----------------------------------------------------

def _solved_3face():
    from liarsdice.cfr import CFRSolver, SmallGame
    g = SmallGame(faces=3)
    s = CFRSolver(g)
    s.iterate(300)
    return g, s.average_strategy()


def test_opponent_model_prior_is_equilibrium():
    from liarsdice.exploit import OpponentModel
    g, eq = _solved_3face()
    ms = OpponentModel(g, eq, clip=0.0).strategy()
    assert max(np.abs(ms[m] - eq[m]).max() for m in eq) < 1e-6


def test_opponent_model_learns_bluff_and_call_rates():
    from liarsdice.cfr import TabularAgent, strategy_from_agent
    from liarsdice.exploit import OpponentModel
    g, eq = _solved_3face()
    rng = np.random.default_rng(0)
    for agent, bluffs in [(BinomialAgent(), False), (BluffingAgent(0.9), True)]:
        opp = TabularAgent(g, strategy_from_agent(g, agent))
        me = TabularAgent(g, eq)
        m = OpponentModel(g, eq)
        prior_bluff = m.bluff_rate()[0]
        for k in range(300):
            seats = [me, opp] if k % 2 == 0 else [opp, me]
            res = play_game(g.cfg, seats, rng, keep_log=True).rounds[0]
            o = 1 if k % 2 == 0 else 0
            m.observe_game(o, int(np.argmax(res.hands[o])), res.history, res.caller)
        # an honest opener never bids a face it lacks; a heavy bluffer often does
        assert (m.bluff_rate()[0] > prior_bluff) == bluffs


def test_best_response_to_model_beats_equilibrium_against_known_opponent():
    from liarsdice.cfr import exploitability, strategy_from_agent
    from liarsdice.exploit import full_best_response, seat_values
    g, eq = _solved_3face()
    honest = strategy_from_agent(g, BinomialAgent())
    br = full_best_response(g, honest)
    assert seat_values(g, br, honest).mean() == pytest.approx(exploitability(g, honest), abs=1e-9)
    assert seat_values(g, br, honest).mean() >= seat_values(g, eq, honest).mean()


def test_safe_exploiter_starts_at_equilibrium_and_respects_risk_cap():
    from liarsdice.cfr import TabularAgent, strategy_from_agent
    from liarsdice.exploit import ExploiterConfig, SafeExploiter
    g, eq = _solved_3face()
    ex = SafeExploiter(g, eq, ExploiterConfig(mode="safe", refit_every=5), rng=np.random.default_rng(1))
    assert ex.blend_weight(0) == 0.0                     # no data -> pure equilibrium
    opp = TabularAgent(g, strategy_from_agent(g, BluffingAgent(0.5)))
    rng = np.random.default_rng(2)
    for k in range(60):
        play_game(g.cfg, [ex, opp] if k % 2 == 0 else [opp, ex], rng)
        for seat in (0, 1):
            lam = ex.blend_weight(seat)
            assert 0.0 <= lam <= 1.0
            assert lam * ex.br_loss[seat] <= max(ex.surplus + ex.cfg.budget, 0.0) + 1e-9
    assert len(ex.stats.payoff) == 60


def test_mixture_matches_game_level_randomisation():
    from liarsdice.cfr import strategy_from_agent
    from liarsdice.exploit import mix_strategies, seat_values
    g, eq = _solved_3face()
    other = strategy_from_agent(g, BinomialAgent())
    opp = strategy_from_agent(g, BluffingAgent(0.3))
    w = (0.3, 0.7)
    mixed = seat_values(g, mix_strategies(g, other, eq, w), opp)
    va, vb = seat_values(g, other, opp), seat_values(g, eq, opp)
    np.testing.assert_allclose(mixed, np.array(w) * va + (1 - np.array(w)) * vb, atol=1e-10)
