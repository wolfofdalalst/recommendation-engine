REWARD_WEIGHTS = {
    "click":      1.0,
    "dwell":      0.03,   # per second, capped at 2.0
    "completion": 3.0,
    "like":       2.0,
    "skip":      -0.5,
}

DWELL_CAP = 2.0

def compute_reward(events: list[dict]) -> float:
    """
    Aggregate raw events into a single normalized reward signal.
    Returns value in [0, 1] (clamped).
    """
    raw = 0.0
    for e in events:
        if e["event_type"] == "dwell":
            raw += min(e["value"] * REWARD_WEIGHTS["dwell"], DWELL_CAP)

        else:
            raw += REWARD_WEIGHTS.get(e["event_type"], 0.0)

    return max(0.0, min(raw / 8.0, 1.0))