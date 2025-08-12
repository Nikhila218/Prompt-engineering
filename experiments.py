import os
import json
import numpy as np
import matplotlib.pyplot as plt
from controller import MycroftController

# --- Config ---
SEEDS = [1, 7, 21, 42, 99]   # multiple seeds for statistical robustness
EPISODES = 60
P_EXPLORE = 0.25
OUTPUT_DIR = "outputs/experiments"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def plot_with_ci(data, title, path, xlab, ylab):
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    x = np.arange(len(mean))
    plt.figure()
    plt.plot(x, mean, label="Mean")
    plt.fill_between(x, mean-std, mean+std, alpha=0.2, label="±1 STD")
    plt.title(title)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def main():
    all_rewards = []
    all_values = []

    for seed in SEEDS:
        print(f"[Run] Seed={seed}")
        ctrl = MycroftController(seed=seed)
        ep_rewards, ep_values = ctrl.train(episodes=EPISODES, p_explore=P_EXPLORE)
        all_rewards.append(ep_rewards)
        all_values.append(ep_values)

    all_rewards = np.array(all_rewards)
    all_values = np.array(all_values)

    # Save metrics
    metrics = {
        "seeds": SEEDS,
        "episodes": EPISODES,
        "p_explore": P_EXPLORE,
        "mean_final_value": float(np.mean(all_values[:, -1])),
        "std_final_value": float(np.std(all_values[:, -1])),
        "mean_final_reward": float(np.mean(all_rewards[:, -1])),
        "std_final_reward": float(np.std(all_rewards[:, -1]))
    }
    with open(os.path.join(OUTPUT_DIR, "experiment_summary.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Save plots
    plot_with_ci(all_rewards, "Q-Learning+UCB: Episode Reward (Mean ± STD)",
                 os.path.join(OUTPUT_DIR, "rewards_mean_std.png"),
                 "Episode", "Reward")
    plot_with_ci(all_values, "Q-Learning+UCB: Final Portfolio Value (Mean ± STD)",
                 os.path.join(OUTPUT_DIR, "values_mean_std.png"),
                 "Episode", "Final Value")

    print(f"Done. Artifacts written to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
