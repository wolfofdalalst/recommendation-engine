import pytest
import numpy as np
from core.bandit.thompson import ThompsonSampling


def make_ts(arm_ids):
    return ThompsonSampling(
        states={arm: {"alpha": 1.0, "beta": 1.0} for arm in arm_ids}
    )


def test_score_returns_float():
    ts = make_ts(["a", "b", "c"])
    score = ts.score("a")
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


def test_score_unseen_arm_uses_prior():
    ts = make_ts([])
    # Unseen arm should fall back to Beta(1,1) = Uniform → still valid
    score = ts.score("new_arm")
    assert 0.0 <= score <= 1.0


def test_update_increases_alpha_on_positive_reward():
    ts = make_ts(["a"])
    alpha_before = ts.states["a"]["alpha"]
    ts.update("a", reward=1.0)
    assert ts.states["a"]["alpha"] > alpha_before


def test_update_increases_beta_on_zero_reward():
    ts = make_ts(["a"])
    beta_before = ts.states["a"]["beta"]
    ts.update("a", reward=0.0)
    assert ts.states["a"]["beta"] > beta_before


def test_high_reward_arm_wins_most_of_the_time():
    """After many updates, the best arm should score highest most of the time."""
    arms = ["low", "high"]
    ts = make_ts(arms)

    # Give "high" a strong signal
    for _ in range(100):
        ts.update("high", reward=1.0)
        ts.update("low", reward=0.0)

    # Over 200 samples, "high" should win the majority
    wins = {"low": 0, "high": 0}
    for _ in range(200):
        scores = {arm: ts.score(arm) for arm in arms}
        winner = max(scores, key=scores.get)
        wins[winner] += 1

    assert wins["high"] > wins["low"], f"Expected high to dominate, got {wins}"


def test_alpha_beta_never_go_below_prior():
    ts = make_ts(["a"])
    for _ in range(50):
        ts.update("a", reward=0.0)
    assert ts.states["a"]["alpha"] >= 1.0
    assert ts.states["a"]["beta"] >= 1.0