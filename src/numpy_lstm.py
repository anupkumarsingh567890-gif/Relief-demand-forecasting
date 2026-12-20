"""Quantile LSTM forward pass in plain numpy (no PyTorch), used by the Streamlit app."""
import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class QuantileLSTMEnsemble:
    """Average of the 5 trained seeds. Same maths as QuantileLSTM in train_evaluate.py, in eval mode."""

    def __init__(self, path, seeds=(0, 1, 2, 3, 4)):
        with np.load(path) as z:
            self.w = {k: z[k] for k in z.files}
        self.seeds = seeds

    @staticmethod
    def _scale(X, mu, sd, log_mask):
        X = np.array(X, dtype=np.float32)
        X[..., log_mask] = np.log1p(X[..., log_mask])
        return (X - mu) / sd

    def _forward(self, xh, xn, prefix):
        w = {k[len(prefix):]: v for k, v in self.w.items() if k.startswith(prefix)}
        n = w["lstm.weight_hh_l0"].shape[1]
        h = np.zeros((len(xh), n), dtype=np.float32)
        c = np.zeros_like(h)
        for t in range(xh.shape[1]):
            g = (xh[:, t] @ w["lstm.weight_ih_l0"].T + w["lstm.bias_ih_l0"]
                 + h @ w["lstm.weight_hh_l0"].T + w["lstm.bias_hh_l0"])
            i, f, cand, o = np.split(g, 4, axis=1)          # PyTorch gate order
            c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(cand)
            h = _sigmoid(o) * np.tanh(c)
        z = np.concatenate([h, xn], axis=1)
        z = np.maximum(z @ w["head.0.weight"].T + w["head.0.bias"], 0)
        out = z @ w["head.3.weight"].T + w["head.3.bias"]
        mid = out[:, 1]
        lo, hi = mid - np.logaddexp(0, out[:, 0]), mid + np.logaddexp(0, out[:, 2])
        return np.stack([lo, mid, hi], axis=1)

    def predict_counts(self, X_hist, X_next, setting):
        """X_hist (n, 8, 8) and X_next (n, 5 or 7) in original units -> P10/P50/P90 incident counts."""
        xh = self._scale(X_hist, self.w["hist_mu"], self.w["hist_sd"], self.w["hist_log"])
        p = f"{setting}_next_"
        xn = self._scale(X_next, self.w[p + "mu"], self.w[p + "sd"], self.w[p + "log"])
        q = np.mean([self._forward(xh, xn, f"{setting}_{s}_") for s in self.seeds], axis=0)
        return np.clip(np.expm1(q), 0, None)
