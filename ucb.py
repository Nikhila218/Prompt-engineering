import numpy as np

class UCBBandit:
    """UCB1 for choosing among fixed allocation presets (arms)."""
    def __init__(self, n_actions, c=1.5):
        self.n = np.zeros(n_actions, dtype=int)     # pull counts per arm
        self.val = np.zeros(n_actions, dtype=float) # mean reward per arm
        self.c = c
        self.t = 0

    def select(self):
        self.t += 1
        # pull each arm at least once
        for a in range(len(self.n)):
            if self.n[a] == 0:
                return a
        ucb = self.val + self.c * np.sqrt(np.log(self.t) / self.n)
        return int(np.argmax(ucb))

    def update(self, a, reward):
        self.n[a] += 1
        self.val[a] += (reward - self.val[a]) / self.n[a]

    # ---- persistence (for controller save/load) ----
    def state_dict(self):
        return {
            "n": self.n.tolist(),
            "val": self.val.tolist(),
            "c": self.c,
            "t": self.t,
        }

    def load_state_dict(self, state):
        self.n = np.array(state["n"], dtype=int)
        self.val = np.array(state["val"], dtype=float)
        self.c = state["c"]
        self.t = state["t"]
