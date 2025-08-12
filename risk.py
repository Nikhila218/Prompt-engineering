import numpy as np

class RiskEvaluator:
    @staticmethod
    def sharpe(returns, eps=1e-8):
        if len(returns) < 2: return 0.0
        r = np.array(returns)
        return float(r.mean() / (r.std() + eps))

    @staticmethod
    def max_drawdown(values):
        if len(values) < 2: return 0.0
        v = np.array(values)
        peak = np.maximum.accumulate(v)
        dd = (v - peak) / peak
        return float(dd.min())
