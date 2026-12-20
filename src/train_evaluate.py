"""
Step 3 - Train the Quantile LSTM and the comparison models, evaluate on 2024-2025.

Task: for each district, forecast next week's number of flood / heavy-rain incidents
as three quantiles: P10 (low), P50 (likely), P90 (high).

Two information settings (see report section 5):
  A  "history only"     - inputs are the last 8 weeks only (+ the calendar week being forecast)
  B  "with rain outlook"- also gets the rainfall total and maximum of the week being forecast.
                          Observed NASA POWER rainfall is used as a stand-in for a perfect
                          one-week rainfall forecast, so B is an upper bound on what a
                          forecast-driven system could achieve.

Models compared in each setting:
  - Seasonal climatology (empirical quantiles per district and calendar week, training years only)
  - Quantile gradient boosting (sklearn HistGradientBoostingRegressor, loss="quantile")
  - LSTM-SVR hybrid (Hasni et al. 2024 idea: LSTM encoder features -> SVR; point forecast only)
  - Quantile LSTM (main model), ensemble of 5 seeds

Split by the date of the week being forecast:
  train  2016-07 .. 2022-12   val  2023   test  2024-01 .. 2025-10
Outputs go to outputs/results and outputs/figures.
"""
from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "outputs" / "results"
FIG = ROOT / "outputs" / "figures"
RES.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

DISTRICTS = ["Jhapa", "Morang", "Sunsari"]
QUANTILES = [0.1, 0.5, 0.9]
SEQ_LEN = 8
SEEDS = [0, 1, 2, 3, 4]
VAL_START, TEST_START = pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")
HIST_COLS = ["rain_sum", "rain_max", "rain_4w", "rh", "t2m", "log_incidents", "woy_sin", "woy_cos"]
LOG_COLS = ["rain_sum", "rain_max", "rain_4w"]          # log1p before scaling (heavy right tail)
torch.set_num_threads(2)


# ---------------------------------------------------------------- data
def build_samples(panel: pd.DataFrame):
    """One sample per (district, target week). History = the SEQ_LEN weeks before the target."""
    panel = panel.sort_values(["district", "week"]).reset_index(drop=True)
    X_hist, X_next_a, X_next_b, y, meta = [], [], [], [], []
    for di, d in enumerate(DISTRICTS):
        q = panel[panel["district"] == d].reset_index(drop=True)
        H = q[HIST_COLS].to_numpy(dtype=np.float32)
        for t in range(SEQ_LEN, len(q)):
            onehot = np.eye(len(DISTRICTS), dtype=np.float32)[di]
            cal = q.loc[t, ["woy_sin", "woy_cos"]].to_numpy(dtype=np.float32)
            rain_next = q.loc[t, ["rain_sum", "rain_max"]].to_numpy(dtype=np.float32)
            X_hist.append(H[t - SEQ_LEN:t])
            X_next_a.append(np.concatenate([cal, onehot]))
            X_next_b.append(np.concatenate([cal, onehot, rain_next]))
            y.append(q.loc[t, "log_incidents"])
            meta.append((d, q.loc[t, "week"], int(q.loc[t, "incidents"]), int(q.loc[t, "week_of_year"])))
    meta = pd.DataFrame(meta, columns=["district", "week", "incidents", "week_of_year"])
    return (np.stack(X_hist), np.stack(X_next_a), np.stack(X_next_b),
            np.array(y, dtype=np.float32), meta)


class Scaler:
    """Fit on training rows only. log1p for rainfall columns, then z-score."""
    def __init__(self, log_mask):
        self.log_mask = np.array(log_mask)

    def _pre(self, X):
        X = X.copy()
        X[..., self.log_mask] = np.log1p(X[..., self.log_mask])
        return X

    def fit(self, X):
        Z = self._pre(X).reshape(-1, X.shape[-1])
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-6
        return self

    def transform(self, X):
        return ((self._pre(X) - self.mu) / self.sd).astype(np.float32)


# ---------------------------------------------------------------- model
class QuantileLSTM(nn.Module):
    """LSTM over the last 8 weeks -> concat with known next-week inputs -> 3 ordered quantiles."""
    def __init__(self, n_hist, n_next, hidden=32, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_hist, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden + n_next, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 3))

    def encode(self, xh):
        _, (h, _) = self.lstm(xh)
        return h[-1]

    def forward(self, xh, xn):
        z = torch.cat([self.drop(self.encode(xh)), xn], dim=1)
        o = self.head(z)
        mid = o[:, 1]
        lo = mid - nn.functional.softplus(o[:, 0])   # P10 <= P50 <= P90 by construction
        hi = mid + nn.functional.softplus(o[:, 2])
        return torch.stack([lo, mid, hi], dim=1)


def pinball(pred, y, qs=QUANTILES):
    """Mean quantile (pinball) loss. pred: (n, 3), y: (n,)"""
    if isinstance(pred, torch.Tensor):
        qs_t = torch.tensor(qs, dtype=pred.dtype)
        e = y.unsqueeze(1) - pred
        return torch.maximum(qs_t * e, (qs_t - 1) * e).mean()
    e = y[:, None] - pred
    qs_a = np.array(qs)
    return float(np.maximum(qs_a * e, (qs_a - 1) * e).mean())


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def train_lstm(seed, Xh_tr, Xn_tr, y_tr, Xh_va, Xn_va, y_va, max_epochs=300, patience=30):
    set_seed(seed)
    m = QuantileLSTM(Xh_tr.shape[-1], Xn_tr.shape[-1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    t = lambda a: torch.from_numpy(a)
    Xh_tr_t, Xn_tr_t, y_tr_t = t(Xh_tr), t(Xn_tr), t(y_tr)
    Xh_va_t, Xn_va_t, y_va_t = t(Xh_va), t(Xn_va), t(y_va)
    g = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, wait, hist = 1e9, None, 0, 0, []
    for ep in range(max_epochs):
        m.train()
        perm = torch.randperm(len(y_tr_t), generator=g)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = pinball(m(Xh_tr_t[b], Xn_tr_t[b]), y_tr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            tr = pinball(m(Xh_tr_t, Xn_tr_t), y_tr_t).item()
            va = pinball(m(Xh_va_t, Xn_va_t), y_va_t).item()
        hist.append((ep, tr, va))
        if va < best - 1e-5:
            best, best_ep, wait = va, ep, 0
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    return m, best_ep, hist


def predict_lstm(m, Xh, Xn):
    with torch.no_grad():
        return m(torch.from_numpy(Xh), torch.from_numpy(Xn)).numpy()


def encode_lstm(m, Xh):
    with torch.no_grad():
        return m.encode(torch.from_numpy(Xh)).numpy()


# ---------------------------------------------------------------- baselines
def climatology(meta, y, tr_mask, window=2):
    """Empirical quantiles of log target per district and calendar week (+-window), training rows only."""
    tr = meta[tr_mask].assign(y=y[tr_mask])
    out = np.zeros((len(meta), 3), dtype=np.float32)
    for i, r in enumerate(meta.itertuples()):
        diff = (tr["week_of_year"] - r.week_of_year).abs()
        diff = np.minimum(diff, 52 - diff)
        sel = tr[(tr["district"] == r.district) & (diff <= window)]["y"]
        out[i] = np.quantile(sel, QUANTILES)
    return out


def flat_features(Xh, Xn, k=4):
    """Tabular version for gradient boosting: last k weeks of every history column + next-week inputs."""
    return np.concatenate([Xh[:, -k:, :].reshape(len(Xh), -1), Xn], axis=1)


# ---------------------------------------------------------------- metrics
def evaluate(pred_log, y_log, meta):
    """Metrics on the incident-count scale. pred_log: (n,3) quantiles of log1p(count)."""
    y = np.expm1(y_log).round().astype(int)
    q = np.clip(np.expm1(pred_log), 0, None)
    lo, mid, hi = np.round(q[:, 0]), q[:, 1], np.round(q[:, 2])   # integer bounds for a count
    active = y > 0
    res = {
        "MAE_P50": float(np.mean(np.abs(mid - y))),
        "RMSE_P50": float(np.sqrt(np.mean((mid - y) ** 2))),
        "MAE_P50_active_weeks": float(np.mean(np.abs(mid[active] - y[active]))),
        "pinball_log": pinball(pred_log, y_log),
        "coverage_P10_P90": float(np.mean((y >= lo) & (y <= hi))),
        "share_below_P90": float(np.mean(y <= hi)),
        "detection_rate": float(np.mean(hi[active] >= 1)),          # active weeks flagged by P90 >= 1
        "false_alarm_rate": float(np.mean(hi[~active] >= 1)),       # quiet weeks flagged by P90 >= 1
        "sum_actual": int(y.sum()),
        "sum_P50": float(mid.sum()),
        "sum_P90": float(hi.sum()),
        # share of all incidents that a P90-level stock would have covered week by week
        "incidents_covered_by_P90": float(np.minimum(y, hi).sum() / y.sum()),
        # threshold-free ranking skill: does a higher P90 go with weeks that had incidents?
        "AUC_P90": float(roc_auc_score(active, q[:, 2])) if active.any() and (~active).any() else None,
    }
    for j, qq in enumerate(QUANTILES):
        res[f"pinball_q{int(qq * 100)}"] = pinball(pred_log[:, [j]], y_log, [qq])
    return res


# ---------------------------------------------------------------- main
def main():
    panel = pd.read_csv(ROOT / "data" / "processed" / "weekly_panel.csv", parse_dates=["week"])
    Xh, Xn_a, Xn_b, y, meta = build_samples(panel)
    tr = (meta["week"] < VAL_START).to_numpy()
    va = ((meta["week"] >= VAL_START) & (meta["week"] < TEST_START)).to_numpy()
    te = (meta["week"] >= TEST_START).to_numpy()
    split_info = {}
    for name, m in [("train", tr), ("val", va), ("test", te)]:
        split_info[name] = {"samples": int(m.sum()),
                            "first_week": str(meta.loc[m, "week"].min().date()),
                            "last_week": str(meta.loc[m, "week"].max().date()),
                            "incidents": int(meta.loc[m, "incidents"].sum()),
                            "weeks_with_incident": int((meta.loc[m, "incidents"] > 0).sum())}
    print("split:", json.dumps(split_info, indent=1))

    sh = Scaler([c in LOG_COLS for c in HIST_COLS]).fit(Xh[tr])
    Xh_s = sh.transform(Xh)
    sa = Scaler([False] * Xn_a.shape[1]).fit(Xn_a[tr])
    sb = Scaler([False] * 5 + [True, True]).fit(Xn_b[tr])
    settings = {"A": sa.transform(Xn_a), "B": sb.transform(Xn_b)}

    clim = climatology(meta, y, tr)
    rows, preds, train_log = [], {}, {}
    zero = np.zeros((len(y), 3), dtype=np.float32)
    for name, p in [("Zero forecast", zero), ("Seasonal climatology", clim)]:
        for s in ["A", "B"]:
            preds[(s, name)] = p

    for s, Xn_s in settings.items():
        # ---- Quantile gradient boosting
        F = flat_features(Xh_s, Xn_s)
        gb = np.zeros((len(y), 3), dtype=np.float32)
        for j, qq in enumerate(QUANTILES):
            mdl = HistGradientBoostingRegressor(loss="quantile", quantile=qq, max_iter=300, learning_rate=0.05,
                                                max_depth=3, min_samples_leaf=20, early_stopping=False,
                                                random_state=0)
            mdl.fit(F[tr], y[tr])
            gb[:, j] = mdl.predict(F)
        gb = np.sort(gb, axis=1)
        preds[(s, "Quantile gradient boosting")] = gb

        # ---- Quantile LSTM: 5 seeds, average quantiles
        lstm_runs, enc_feats, epochs = [], [], []
        for seed in SEEDS:
            m, best_ep, hist = train_lstm(seed, Xh_s[tr], Xn_s[tr], y[tr], Xh_s[va], Xn_s[va], y[va])
            lstm_runs.append(predict_lstm(m, Xh_s, Xn_s))
            enc_feats.append(np.concatenate([encode_lstm(m, Xh_s), Xn_s], axis=1))
            epochs.append(best_ep)
            train_log[f"{s}_seed{seed}"] = {"best_epoch": best_ep, "history": hist}
        lstm = np.mean(lstm_runs, axis=0)
        preds[(s, "Quantile LSTM")] = lstm
        seed_test = [evaluate(r[te], y[te], meta[te]) for r in lstm_runs]
        train_log[f"{s}_seed_test_metrics"] = seed_test

        # ---- LSTM-SVR hybrid: SVR on the LSTM encoding (C chosen on validation), point forecast only
        svr_runs = []
        for Z in enc_feats:
            best_c, best_mae = None, 1e9
            for C in [0.1, 1.0, 10.0]:
                mae = np.mean(np.abs(SVR(C=C, epsilon=0.05).fit(Z[tr], y[tr]).predict(Z[va]) - y[va]))
                if mae < best_mae:
                    best_c, best_mae = C, mae
            svr_runs.append(SVR(C=best_c, epsilon=0.05).fit(Z[tr], y[tr]).predict(Z))
        sv = np.mean(svr_runs, axis=0)
        preds[(s, "LSTM-SVR hybrid")] = np.stack([sv, sv, sv], axis=1).astype(np.float32)

    # ---------------- evaluation table
    order = ["Zero forecast", "Seasonal climatology", "Quantile gradient boosting", "LSTM-SVR hybrid", "Quantile LSTM"]
    for s in ["A", "B"]:
        for name in order:
            p = preds[(s, name)]
            for split, m in [("val", va), ("test", te)]:
                r = evaluate(p[m], y[m], meta[m])
                if name in ("Zero forecast", "LSTM-SVR hybrid"):   # point forecasts: no interval
                    for k in ["pinball_log", "coverage_P10_P90", "share_below_P90", "detection_rate",
                              "false_alarm_rate", "sum_P90", "incidents_covered_by_P90",
                              "pinball_q10", "pinball_q50", "pinball_q90"]:
                        r[k] = None
                    # for the SVR hybrid the AUC is computed from its single point forecast
                    r["AUC_P90"] = None if name == "Zero forecast" else r["AUC_P90"]
                rows.append({"setting": s, "model": name, "split": split, **r})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RES / "metrics.csv", index=False)

    # ---------------- per-week test predictions
    out = meta[te].copy().reset_index(drop=True)
    out["rain_sum_mm"] = panel.set_index(["district", "week"]).loc[list(zip(out.district, out.week)), "rain_sum"].to_numpy()
    for s in ["A", "B"]:
        for name, tag in [("Quantile LSTM", "lstm"), ("Quantile gradient boosting", "gbm"),
                          ("Seasonal climatology", "clim")]:
            q = np.clip(np.expm1(preds[(s, name)][te]), 0, None)
            out[f"{tag}{s}_p10"], out[f"{tag}{s}_p50"], out[f"{tag}{s}_p90"] = q[:, 0], q[:, 1], q[:, 2]
        out[f"svr{s}_p50"] = np.clip(np.expm1(preds[(s, "LSTM-SVR hybrid")][te][:, 1]), 0, None)
    out.to_csv(RES / "test_predictions.csv", index=False)

    # seed spread for the main model
    spread = {}
    for s in ["A", "B"]:
        st = pd.DataFrame(train_log[f"{s}_seed_test_metrics"])
        spread[s] = {k: {"min": float(st[k].min()), "max": float(st[k].max())}
                     for k in ["MAE_P50", "pinball_log", "coverage_P10_P90", "detection_rate"]}
        spread[s]["best_epochs"] = [train_log[f"{s}_seed{i}"]["best_epoch"] for i in SEEDS]
    with open(RES / "run_info.json", "w") as f:
        json.dump({"split": split_info, "seq_len": SEQ_LEN, "seeds": SEEDS, "quantiles": QUANTILES,
                   "hist_features": HIST_COLS, "lstm_seed_spread_test": spread,
                   "n_params_lstm": {s: sum(p.numel() for p in QuantileLSTM(Xh.shape[-1], settings[s].shape[1]).parameters())
                                     for s in settings}}, f, indent=2)
    with open(RES / "training_history.json", "w") as f:
        json.dump({k: v for k, v in train_log.items() if not k.endswith("test_metrics")}, f)

    # ---------------- figures
    for s in ["A", "B"]:
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        for ax, d in zip(axes, DISTRICTS):
            q = out[out["district"] == d]
            ax.fill_between(q["week"], q[f"lstm{s}_p10"], q[f"lstm{s}_p90"], color="#9fbfdf", alpha=0.6, label="P10-P90")
            ax.plot(q["week"], q[f"lstm{s}_p50"], color="#1f4e79", lw=1.2, label="P50")
            ax.scatter(q["week"], q["incidents"], s=10, color="#c0504d", zorder=3, label="Actual")
            ax.set_ylabel(d)
        axes[0].legend(loc="upper left", ncol=3)
        axes[0].set_title(f"Quantile LSTM, setting {s}: test period 2024-2025")
        plt.tight_layout(); plt.savefig(FIG / f"05_test_forecast_setting{s}.png", dpi=150); plt.close()

    h = train_log["B_seed0"]["history"]
    plt.figure(figsize=(7, 4))
    plt.plot([e for e, _, _ in h], [a for _, a, _ in h], label="train")
    plt.plot([e for e, _, _ in h], [b for _, _, b in h], label="validation (2023)")
    plt.xlabel("epoch"); plt.ylabel("pinball loss (log scale)"); plt.legend()
    plt.title("Quantile LSTM training curve (setting B, seed 0)")
    plt.tight_layout(); plt.savefig(FIG / "06_training_curve.png", dpi=150); plt.close()

    pd.set_option("display.width", 220)
    print(metrics[metrics.split == "test"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
