from abc import ABC, abstractmethod
from typing import List
import numpy as np

class BanditAlgorithm(ABC):
    @abstractmethod
    def score(self, arm_id: str, context: np.ndarray | None = None) -> float:
        """Return a scalar score for this arm. Higher = recommend this."""
        ...

    @abstractmethod
    def update(self, arm_id: str, reward: float, context: np.ndarray | None = None):
        """Update internal state after observing reward."""
        ...