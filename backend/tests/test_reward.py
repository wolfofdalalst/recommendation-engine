import pytest
from core.reward import compute_reward


def test_empty_events_gives_zero():
    assert compute_reward([]) == 0.0


def test_click_gives_positive_reward():
    events = [{"event_type": "click", "value": 0}]
    assert compute_reward(events) > 0.0


def test_skip_alone_gives_zero_floor():
    events = [{"event_type": "skip", "value": 0}]
    # Reward is clamped at 0.0 minimum
    assert compute_reward(events) == 0.0


def test_completion_gives_high_reward():
    full = [
        {"event_type": "click", "value": 0},
        {"event_type": "completion", "value": 0},
        {"event_type": "like", "value": 0},
    ]
    partial = [{"event_type": "click", "value": 0}]
    assert compute_reward(full) > compute_reward(partial)


def test_dwell_time_is_capped():
    short_dwell = [{"event_type": "dwell", "value": 30}]
    long_dwell = [{"event_type": "dwell", "value": 3000}]   # unrealistic
    very_long_dwell = [{"event_type": "dwell", "value": 30000}]

    r_long = compute_reward(long_dwell)
    r_very_long = compute_reward(very_long_dwell)
    # Cap means these should be equal
    assert r_long == r_very_long


def test_reward_always_in_zero_one():
    all_positive = [
        {"event_type": "click", "value": 0},
        {"event_type": "completion", "value": 0},
        {"event_type": "like", "value": 0},
        {"event_type": "dwell", "value": 999},
    ]
    assert 0.0 <= compute_reward(all_positive) <= 1.0
    assert 0.0 <= compute_reward([{"event_type": "skip", "value": 0}]) <= 1.0


def test_reward_is_deterministic():
    events = [{"event_type": "click", "value": 0}, {"event_type": "dwell", "value": 45}]
    assert compute_reward(events) == compute_reward(events)