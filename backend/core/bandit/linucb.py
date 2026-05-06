import numpy as np
from .base import BanditAlgorithm

class LinUCB(BanditAlgorithm):
    """
    Disjoint LinUCB. Each arm has its own linear model.
    context: fixed-dim feature vector (user context)
    """
    def __init__(self, n_features: int, alpha: float = 1.0):
        self.alpha = alpha          # exploration parameter
        self.d = n_features
        self.A: dict[str, np.ndarray] = {}   # d×d identity per arm
        self.b: dict[str, np.ndarray] = {}   # d-dim reward accumulator

    def _init_arm(self, arm_id: str):
        self.A[arm_id] = np.identity(self.d)
        self.b[arm_id] = np.zeros(self.d)

    def score(self, arm_id: str, context: np.ndarray) -> float:
        if arm_id not in self.A:
            self._init_arm(arm_id)
        A_inv = np.linalg.inv(self.A[arm_id])
        theta = A_inv @ self.b[arm_id]
        ucb = theta @ context + self.alpha * np.sqrt(context @ A_inv @ context)
        return float(ucb)

    def update(self, arm_id: str, reward: float, context: np.ndarray):
        if arm_id not in self.A:
            self._init_arm(arm_id)
        self.A[arm_id] += np.outer(context, context)
        self.b[arm_id] += reward * context