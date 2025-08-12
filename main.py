import argparse, os, json, numpy as np, matplotlib.pyplot as plt
from controller import MycroftController

def plot_series(y, title, path, xlab, ylab):
    plt.figure()
    plt.plot(y)
    plt.title(title)
    plt.xlabel(xlab); plt.ylabel(ylab)
    plt.tight_layout()
    plt.savefig(path); plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=35)
    parser.add_argument("--seed", type=int, default=7)
    # NEW: persistence flags
    parser.add_argument("--load_memory", action="store_true")
    parser.add_argument("--save_memory", action="store_true")
    parser.add_argument("--memory_path", type=str, default="outputs/memory.pkl")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    ctrl = MycroftController(seed=args.seed)

    # NEW: optionally load prior memory
    if args.load_memory:
        ok = ctrl.load_memory(args.memory_path)
        print("Loaded memory:", ok)

    # Train Q-learning with UCB exploration blended in
    ep_rewards, ep_values = ctrl.train(episodes=args.episodes, p_explore=0.25)
    plot_series(ep_rewards, "Q-Learning: Episode Reward", "outputs/q_learning_rewards.png", "Episode", "Reward")
    plot_series(ep_values, "Q-Learning: Final Portfolio Value per Episode", "outputs/q_learning_values.png", "Episode", "Final Value")

    # Evaluate greedy policy
    eval_metrics = ctrl.evaluate_greedy()
    with open("outputs/eval_metrics.json","w") as f:
        json.dump(eval_metrics, f, indent=2)

    # UCB-only run to visualize exploration dynamics
    cum_r, vals = ctrl.run_ucb_session(horizon=500)
    plot_series(cum_r, "UCB: Cumulative Reward", "outputs/ucb_cumulative_reward.png", "Step", "Cum Reward")
    plot_series(vals, "UCB: Portfolio Value Over Time", "outputs/ucb_portfolio_value.png", "Step", "Value")

    # NEW: optionally save memory
    if args.save_memory:
        ctrl.save_memory(args.memory_path)
        print("Saved memory to", args.memory_path)

    print("Done. Artifacts written to ./outputs:")
    for fn in ["q_learning_rewards.png","q_learning_values.png","ucb_cumulative_reward.png","ucb_portfolio_value.png","eval_metrics.json"]:
        print(" -", fn)

if __name__ == "__main__":
    main()
