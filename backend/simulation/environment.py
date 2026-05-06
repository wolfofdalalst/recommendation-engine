import numpy as np


class BanditEnvironment:
    """
    Simulates a content pool where each item has a true hidden reward probability.
    You never get to see true_probs in production — only sampled rewards.
    """

    def __init__(self, n_arms: int, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.arm_ids = [f"content_{i}" for i in range(n_arms)]
        # Each arm has a true reward probability in [0.05, 0.95]
        self.true_probs: dict[str, float] = {
            arm: float(self.rng.uniform(0.05, 0.95))
            for arm in self.arm_ids
        }
        self.optimal_arm = max(self.true_probs, key=self.true_probs.get)
        self.optimal_reward = self.true_probs[self.optimal_arm]

    def pull(self, arm_id: str) -> float:
        """Simulate user engagement: Bernoulli draw from true probability."""
        p = self.true_probs[arm_id]
        return float(self.rng.random() < p)

    def context_for_arm(self, arm_id: str, n_features: int = 5) -> np.ndarray:
        """
        For LinUCB: return a deterministic feature vector per arm.
        In production this would be user+item features.
        """
        rng = np.random.default_rng(hash(arm_id) % (2**32))
        return rng.standard_normal(n_features)

    def describe(self):
        print("=== Environment ===")
        for arm, p in sorted(self.true_probs.items(), key=lambda x: -x[1]):
            marker = " ← OPTIMAL" if arm == self.optimal_arm else ""
            print(f"  {arm}: true_p = {p:.3f}{marker}")