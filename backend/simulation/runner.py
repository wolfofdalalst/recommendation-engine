import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from environment import BanditEnvironment
from core.bandit.thompson import ThompsonSampling
from core.bandit.linucb import LinUCB
from core.bandit.epsilon_greedy import EpsilonGreedy


N_ARMS = 10
N_ROUNDS = 2000
N_FEATURES = 5


def run_simulation(algo, env: BanditEnvironment, n_rounds: int) -> list[float]:
    """
    Returns cumulative regret at each round.
    Regret = optimal_reward - actual_reward (what you LOST by not picking optimal).
    """
    cumulative_regret = []
    total_regret = 0.0

    for t in range(n_rounds):
        # Score all arms and pick the best according to the algorithm
        context = np.random.standard_normal(N_FEATURES)  # simulated user context

        scores = {
            arm: algo.score(arm, context)
            for arm in env.arm_ids
        }
        chosen_arm = max(scores, key=scores.get)

        # Pull the arm (observe reward)
        reward = env.pull(chosen_arm)

        # Update the algorithm
        algo.update(chosen_arm, reward, context)

        # Compute regret for this round
        regret = env.optimal_reward - env.true_probs[chosen_arm]
        total_regret += regret
        cumulative_regret.append(total_regret)

    return cumulative_regret


def main():
    env = BanditEnvironment(n_arms=N_ARMS)
    env.describe()
    print()

    algorithms = {
        "Thompson Sampling": ThompsonSampling(
            states={arm: {"alpha": 1.0, "beta": 1.0} for arm in env.arm_ids}
        ),
        "LinUCB (α=1.0)": LinUCB(n_features=N_FEATURES, alpha=1.0),
        "ε-Greedy (ε=0.1)": EpsilonGreedy(epsilon=0.1),
        "Random Baseline": EpsilonGreedy(epsilon=1.0),  # pure random
    }

    results = {}
    for name, algo in algorithms.items():
        regret = run_simulation(algo, env, N_ROUNDS)
        results[name] = regret
        final = regret[-1]
        print(f"{name:25s} → cumulative regret after {N_ROUNDS} rounds: {final:.2f}")

    # Plot
    plt.figure(figsize=(10, 5))
    for name, regret in results.items():
        plt.plot(regret, label=name)
    plt.xlabel("Round")
    plt.ylabel("Cumulative Regret")
    plt.title("Bandit Algorithm Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("simulation/regret_curves.png", dpi=150)
    plt.show()
    print("\nPlot saved to simulation/regret_curves.png")


if __name__ == "__main__":
    main()