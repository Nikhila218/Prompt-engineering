import os
import pickle
import numpy as np
from env.market_env import ToyMarketEnv
from agents.q_learning import TabularQ
from agents.ucb import UCBBandit
from tools.risk import RiskEvaluator

class MycroftController:
    def __init__(self, seed=0, lambda_risk=0.1):
        self.env = ToyMarketEnv(seed=seed)
        self.q = TabularQ(n_actions=self.env.n_actions)
        self.ucb = UCBBandit(n_actions=self.env.n_actions)
        self.risk = RiskEvaluator()
        self.lambda_risk = lambda_risk
        self.hist_values = []
        self.hist_returns = []

            # ---- persistence helpers ----
    def save_memory(self, path="outputs/memory.pkl"):
        """Save Q-table + UCB state so training can continue next run."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "q_agent": self.q.state_dict(),
            "ucb": self.ucb.state_dict(),
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load_memory(self, path="outputs/memory.pkl"):
        """Load previously saved Q-table + UCB state. Returns True if loaded."""
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.q.load_state_dict(payload["q_agent"])
        self.ucb.load_state_dict(payload["ucb"])
        return True


    def _risk_penalty(self, window=20):
        if len(self.hist_returns) < window: return 0.0
        return float(np.var(self.hist_returns[-window:]))

    def train(self, episodes=30, p_explore=0.25):
        ep_rewards, ep_final_values = [], []
        for _ in range(episodes):
            s = self.env.reset()
            self.hist_values = [self.env.portfolio_value]
            self.hist_returns = []
            done = False
            total = 0.0
            while not done:
                use_ucb = (np.random.rand() < p_explore)
                a = self.ucb.select() if use_ucb else self.q.act(s)
                s2, raw_ret, done, info = self.env.step(a)
                self.hist_returns.append(raw_ret)
                self.hist_values.append(info["value"])
                r = raw_ret - self.lambda_risk * self._risk_penalty()
                self.q.learn(s, a, r, s2, done)
                if use_ucb: self.ucb.update(a, r)
                s = s2
                total += r
            ep_rewards.append(total)
            ep_final_values.append(self.hist_values[-1])
        return ep_rewards, ep_final_values

    def evaluate_greedy(self):
        s = self.env.reset()
        values = [self.env.portfolio_value]
        rets = []
        done = False
        while not done:
            a = int(np.argmax(self.q.Q[s])) if s in self.q.Q else 0
            s, raw_ret, done, info = self.env.step(a)
            rets.append(raw_ret)
            values.append(info["value"])
        return {
            "total_reward": float(np.sum(rets)),
            "final_value": float(values[-1]),
            "sharpe": self.risk.sharpe(rets),
            "max_drawdown": self.risk.max_drawdown(values)
        }

    def run_ucb_session(self, horizon=500):
        s = self.env.reset()
        values = [self.env.portfolio_value]
        cum_rewards = []
        done = False
        total = 0.0
        while not done and self.env.t < horizon:
            a = self.ucb.select()
            s, raw_ret, done, info = self.env.step(a)
            self.ucb.update(a, raw_ret)
            total += raw_ret
            cum_rewards.append(total)
            values.append(info["value"])
        return cum_rewards, values
     # ---- NEW: persistence helpers ----
    def save_memory(self, path="outputs/memory.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "q_agent": self.q.state_dict(),
            "ucb": self.ucb.state_dict(),
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load_memory(self, path="outputs/memory.pkl"):
        if not os.path.exists(path): 
            return False
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.q.load_state_dict(payload["q_agent"])
        self.ucb.load_state_dict(payload["ucb"])
        return True
