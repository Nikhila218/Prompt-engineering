import numpy as np

class ToyMarketEnv:
    """Correlated random-walk market for N assets. Fast + reproducible."""
    def __init__(self, n_assets=3, steps=1500, seed=0, lookback=3):
        self.n_assets = n_assets
        self.steps = steps
        self.lookback = lookback
        self.rng = np.random.RandomState(seed)
        # Factor model: common factor + idiosyncratic noise
        f = self.rng.normal(0, 0.004, size=steps)
        eps = self.rng.normal(0, 0.005, size=(steps, n_assets))
        beta = np.linspace(0.6, 1.2, n_assets)
        self.returns = (f[:, None] * beta[None, :]) + eps
        self.allocations = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0],
            [1/3, 1/3, 1/3]
        ])
        self.reset()

    @property
    def n_actions(self):
        return len(self.allocations)

    def reset(self):
        self.t = self.lookback
        self.weights = np.array([1/3, 1/3, 1/3])
        self.portfolio_value = 1.0
        self.portfolio_returns = []
        return self._get_state()

    def _get_state(self):
        window = self.returns[self.t-self.lookback:self.t, :]
        momentum = np.sign(window).astype(int).flatten()       # {-1,0,1} * lookback * assets
        wq = (np.round(self.weights*10)/10.0).astype(float)    # quantized weights for tabular state
        return tuple(list(momentum) + list(wq))

    def step(self, action_idx):
        self.weights = self.allocations[action_idx]
        r_vec = self.returns[self.t, :]
        port_ret = float(np.dot(self.weights, r_vec))
        self.portfolio_returns.append(port_ret)
        self.portfolio_value *= (1.0 + port_ret)
        self.t += 1
        done = self.t >= self.steps
        return self._get_state(), port_ret, done, {"value": self.portfolio_value}
