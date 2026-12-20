"""
Step 6 - Train the Quantile LSTM exactly as in train_evaluate.py and save the weights for the web app.

Writes models/quantile_lstm.npz: weights of the 5 seeds for settings A and B, plus the scalers.
The Streamlit app reads this file with plain numpy (src/numpy_lstm.py), so PyTorch is not needed there.
At the end the saved models are checked against outputs/results/test_predictions.csv.
"""
import numpy as np
import pandas as pd

import train_evaluate as te
from numpy_lstm import QuantileLSTMEnsemble

MODELS = te.ROOT / "models"
TOLERANCE = 0.05   # incidents per week


def main():
    MODELS.mkdir(exist_ok=True)
    panel = pd.read_csv(te.ROOT / "data" / "processed" / "weekly_panel.csv", parse_dates=["week"])
    Xh, Xn_a, Xn_b, y, meta = te.build_samples(panel)
    tr = (meta["week"] < te.VAL_START).to_numpy()
    va = ((meta["week"] >= te.VAL_START) & (meta["week"] < te.TEST_START)).to_numpy()
    test = (meta["week"] >= te.TEST_START).to_numpy()

    hist_scaler = te.Scaler([c in te.LOG_COLS for c in te.HIST_COLS]).fit(Xh[tr])
    next_scalers = {"A": te.Scaler([False] * Xn_a.shape[1]).fit(Xn_a[tr]),
                    "B": te.Scaler([False] * 5 + [True, True]).fit(Xn_b[tr])}
    Xh_s = hist_scaler.transform(Xh)

    out = {"hist_mu": hist_scaler.mu, "hist_sd": hist_scaler.sd, "hist_log": hist_scaler.log_mask}
    for s, Xn in {"A": Xn_a, "B": Xn_b}.items():
        sc = next_scalers[s]
        Xn_s = sc.transform(Xn)
        out.update({f"{s}_next_mu": sc.mu, f"{s}_next_sd": sc.sd, f"{s}_next_log": sc.log_mask})
        for seed in te.SEEDS:
            m, best_ep, _ = te.train_lstm(seed, Xh_s[tr], Xn_s[tr], y[tr], Xh_s[va], Xn_s[va], y[va])
            for k, v in m.state_dict().items():
                out[f"{s}_{seed}_{k}"] = v.numpy()
            print(f"setting {s} seed {seed}: best epoch {best_ep}")
    np.savez_compressed(MODELS / "quantile_lstm.npz", **out)

    # check: the numpy version must reproduce the predictions used in the report
    ens = QuantileLSTMEnsemble(MODELS / "quantile_lstm.npz")
    T = pd.read_csv(te.RES / "test_predictions.csv")
    for s, Xn in {"A": Xn_a, "B": Xn_b}.items():
        pred = ens.predict_counts(Xh[test], Xn[test], s)
        ref = T[[f"lstm{s}_p10", f"lstm{s}_p50", f"lstm{s}_p90"]].to_numpy()
        diff = float(np.abs(pred - ref).max())
        print(f"{'PASS' if diff < TOLERANCE else 'FAIL'}  setting {s}: "
              f"largest difference from test_predictions.csv = {diff:.5f} incidents")


if __name__ == "__main__":
    main()
