import pytest
import numpy as np
from core.bandit.linucb import LinUCB


N_FEATURES = 4


def test_score_returns_float():
    linucb = LinUCB(n_features=N_FEATURES, alpha=1.0)
    ctx = np.random.standard_normal(N_FEATURES)
    score = linucb.score("arm_1", context=ctx)
    assert isinstance(score, float)


def test_unseen_arm_gets_high_ucb():
    """New arms should have high uncertainty → high UCB score for exploration."""
    linucb = LinUCB(n_features=N_FEATURES, alpha=1.0)
    ctx = np.ones(N_FEATURES)
    score = linucb.score("brand_new_arm", context=ctx)
    # UCB on identity matrix with alpha=1 should be > 0
    assert score > 0


def test_update_changes_state():
    linucb = LinUCB(n_features=N_FEATURES, alpha=1.0)
    ctx = np.ones(N_FEATURES)
    linucb.update("arm_1", reward=1.0, context=ctx)
    assert "arm_1" in linucb.A
    assert "arm_1" in linucb.b
    assert not np.allclose(linucb.b["arm_1"], np.zeros(N_FEATURES))


def test_learns_correct_arm_in_linear_environment():
    """
    If arm_0's features align with a fixed reward vector,
    LinUCB should learn to prefer it.
    """
    np.random.seed(0)
    n_features = 3
    linucb = LinUCB(n_features=n_features, alpha=0.1)  # low alpha = exploit more

    # True reward = dot(context, theta_star)
    theta_star = np.array([1.0, 0.0, 0.0])

    arm_contexts = {
        "good_arm": np.array([1.0, 0.0, 0.0]),   # aligns with theta_star
        "bad_arm":  np.array([0.0, 1.0, 0.0]),   # orthogonal
    }

    for _ in range(200):
        for arm_id, ctx in arm_contexts.items():
            reward = float(np.dot(ctx, theta_star)) + np.random.normal(0, 0.1)
            reward = max(0.0, min(1.0, reward))
            linucb.update(arm_id, reward=reward, context=ctx)

    good_score = linucb.score("good_arm", context=arm_contexts["good_arm"])
    bad_score = linucb.score("bad_arm", context=arm_contexts["bad_arm"])
    assert good_score > bad_score, f"good={good_score:.3f}, bad={bad_score:.3f}"


def test_different_alphas_affect_exploration():
    """Higher alpha → higher UCB score (more exploration)."""
    ctx = np.ones(N_FEATURES)
    arm = "arm_x"

    conservative = LinUCB(n_features=N_FEATURES, alpha=0.01)
    aggressive = LinUCB(n_features=N_FEATURES, alpha=5.0)

    s1 = conservative.score(arm, ctx)
    s2 = aggressive.score(arm, ctx)
    assert s2 > s1