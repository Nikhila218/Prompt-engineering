import numpy as np
from collections import defaultdict
from ast import literal_eval  # safe tuple parser

class TabularQ:
    def __init__(self, n_actions, alpha=0.2, gamma=0.95, eps=1.0, eps_min=0.05, eps_decay=0.999):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.Q = defaultdict(lambda: np.zeros(n_actions, dtype=float))

    def act(self, state):
        if np.random.rand() < self.eps:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def learn(self, s, a, r, s2, done):
        q_next = 0.0 if done else np.max(self.Q[s2])
        td = r + self.gamma * q_next - self.Q[s][a]
        self.Q[s][a] += self.alpha * td
        self.eps = max(self.eps_min, self.eps * self.eps_decay)

    # ---------- persistence ----------
    def state_dict(self):
        """Return a JSON/pickle-friendly snapshot of the agent."""
        return {
            "Q": {str(k): v.tolist() for k, v in self.Q.items()},
            "alpha": self.alpha,
            "gamma": self.gamma,
            "eps": self.eps,
            "eps_min": self.eps_min,
            "eps_decay": self.eps_decay,
            "n_actions": self.n_actions,
        }

    def load_state_dict(self, state):
        """Load a snapshot produced by state_dict()."""
        self.alpha = state["alpha"]
        self.gamma = state["gamma"]
        self.eps = state["eps"]
        self.eps_min = state["eps_min"]
        self.eps_decay = state["eps_decay"]
        self.n_actions = state["n_actions"]

        self.Q = defaultdict(lambda: np.zeros(self.n_actions, dtype=float))
        for k, arr in state["Q"].items():
            # keys are stringified tuples, e.g. "(1, 0, -1, 0.3, 0.3, 0.4)"
            t = tuple(literal_eval(k))
            self.Q[t] = np.array(arr, dtype=float)

    # optional file helpers (controller already wraps this, but handy for tests)
    def save(self, path):
        import os, pickle
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.state_dict(), f)

    def load(self, path):
        import os, pickle
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.load_state_dict(state)
        return True
