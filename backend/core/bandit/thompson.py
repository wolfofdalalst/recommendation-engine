import numpy as np
from .base import BanditAlgorithm

class ThompsonSampling(BanditAlgorithm):
    """
    Beta-Bernoulli Thompson Sampling.
    Works on normalized reward in [0, 1].
    """
    def  __init__(self, states: dict[str, dict]):
        # states: {arm_id: {"alpha": float, "beta": float}}
        self.states = states
        
    def score(self, arm_id: str, context = None) -> float:
        s = self.states.get(arm_id, {"alpha": 1.0, "beta": 1.0})
        return np.random.beta(s["alpha"], s["beta"])

    def update(self, arm_id: str, reward: float, context = None):
        if arm_id not in self.states:
            self.states[arm_id] = {"alpha": 1.0, "beta": 1.0} 
        self.states[arm_id]["alpha"] += reward
        self.states[arm_id]["beta"] += (1.0 - reward)
    