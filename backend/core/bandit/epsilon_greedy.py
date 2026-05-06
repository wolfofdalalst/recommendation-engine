import numpy as np
from .base import BanditAlgorithm


class EpsilonGreedy(BanditAlgorithm):
    def __init__(self, epsilon: float = 0.1):
        self.epsilon = epsilon
        self.counts: dict[str, int] = {}
        self.values: dict[str, float] = {}

    def score(self, arm_id: str, context=None) -> float:
        if arm_id not in self.counts or self.counts[arm_id] == 0:
            return float("inf")  # force exploration of unseen arms

        if np.random.random() < self.epsilon:
            return np.random.random()  # random score → exploratory pick
        return self.values[arm_id]

    def update(self, arm_id: str, reward: float, context=None):
        if arm_id not in self.counts:
            self.counts[arm_id] = 0
            self.values[arm_id] = 0.0
        self.counts[arm_id] += 1
        n = self.counts[arm_id]
        # Incremental mean update
        self.values[arm_id] += (reward - self.values[arm_id]) / n