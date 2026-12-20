"""
Step 5 - Side-by-side comparison of the Quantile LSTM with
  * Quantile gradient boosting (HistGradientBoostingRegressor, loss="quantile")
  * LSTM-SVR hybrid (Hasni et al., 2024: LSTM encoding -> SVR, point forecast)
  * Seasonal climatology (no-learning benchmark)
Reads outputs/results/metrics.csv and test_predictions.csv written by train_evaluate.py.
Writes outputs/results/model_comparison_test.csv and figures 07-09.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "outputs" / "results", ROOT / "outputs" / "figures"
MODELS = [("Quantile LSTM", "lstm"), ("Quantile gradient boosting", "gbm"),
          ("LSTM-SVR hybrid", "svr"), ("Seasonal climatology", "clim")]
COLORS = {"Quantile LSTM": "#1f4e79", "Quantile gradient boosting": "#7f9fbf",
          "LSTM-SVR hybrid": "#c0504d", "Seasonal climatology": "#b0b0b0"}


def main():
    M = pd.read_csv(RES / "metrics.csv")
    T = pd.read_csv(RES / "test_predictions.csv", parse_dates=["week"])
    act = (T["incidents"] > 0).to_numpy()
    n_act, n_quiet = int(act.sum()), int((~act).sum())

    rows = []
    for s in ["B", "A"]:
        for name, tag in MODELS:
            r = M[(M.setting == s) & (M.model == name) & (M.split == "test")].iloc[0]
            # alert level used for flagging: P90 for quantile models, the point forecast for the SVR hybrid
            col = f"{'clim' + 'A' if tag == 'clim' else tag + s}_{'p50' if tag == 'svr' else 'p90'}"
            alert = T[col].round().to_numpy()
            flagged = alert >= 1
            rows.append({
                "setting": "B (with rain outlook)" if s == "B" else "A (history only)",
                "model": name,
                "output": "point forecast" if tag == "svr" else "P10 / P50 / P90",
                "pinball_loss": None if tag == "svr" else round(r.pinball_log, 4),
                "pinball_loss_P90": None if tag == "svr" else round(r.pinball_q90, 4),
                "AUC": round(r.AUC_P90, 3),
                "flood_weeks_flagged": f"{int((flagged & act).sum())} of {n_act}",
                "quiet_weeks_flagged": f"{int((flagged & ~act).sum())} of {n_quiet}",
                "incidents_within_alert_level": f"{int(np.minimum(T['incidents'], alert).sum())} of {int(T['incidents'].sum())}",
                "sum_of_alert_level": int(alert.sum()),
                "MAE_P50": round(r.MAE_P50, 3),
                "RMSE_P50": round(r.RMSE_P50, 3),
            })
    comp = pd.DataFrame(rows)
    comp.to_csv(RES / "model_comparison_test.csv", index=False)

    # ---- figure 07: headline metrics, setting B
    b = comp[comp.setting.str.startswith("B")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    names = b["model"].tolist()
    cols = [COLORS[n] for n in names]
    short = ["Q-LSTM", "Q-GBM", "LSTM-SVR", "Climatology"]
    axes[0].bar(short, b["AUC"], color=cols); axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title("AUC: separating flood weeks\n(higher is better)")
    for i, v in enumerate(b["AUC"]):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center")
    pb = b["pinball_loss"].fillna(0)
    axes[1].bar(short, pb, color=cols); axes[1].set_title("Pinball loss, all quantiles\n(lower is better)")
    for i, v in enumerate(b["pinball_loss"]):
        axes[1].text(i, (v if pd.notna(v) else 0) + 0.001, "n/a (point)" if pd.isna(v) else f"{v:.4f}", ha="center")
    det = b["flood_weeks_flagged"].str.split(" ").str[0].astype(int)
    fa = b["quiet_weeks_flagged"].str.split(" ").str[0].astype(int)
    x = np.arange(len(short))
    axes[2].bar(x - 0.2, det, 0.4, color="#1f4e79", label=f"flood weeks flagged (of {n_act})")
    axes[2].bar(x + 0.2, fa, 0.4, color="#c0504d", label=f"quiet weeks flagged (of {n_quiet})")
    axes[2].set_xticks(x); axes[2].set_xticklabels(short); axes[2].legend(fontsize=8)
    axes[2].set_title("Alerts in the test period")
    fig.suptitle("Model comparison, test 2024-2025, setting B (with rain outlook)")
    plt.tight_layout(); plt.savefig(FIG / "07_model_comparison.png", dpi=150); plt.close()

    # ---- figure 08: 2024 monsoon, Jhapa, the three learned models side by side
    j = T[(T.district == "Jhapa") & T.week.between("2024-06-01", "2024-10-14")]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (name, tag) in zip(axes, MODELS[:3]):
        if tag == "svr":
            ax.plot(j.week, j["svrB_p50"], color=COLORS[name], marker="s", ms=3, label="point forecast")
        else:
            ax.fill_between(j.week, j[f"{tag}B_p10"], j[f"{tag}B_p90"], color=COLORS[name], alpha=0.35, label="P10-P90")
            ax.plot(j.week, j[f"{tag}B_p50"], color=COLORS[name], lw=1, label="P50")
        ax.scatter(j.week, j.incidents, color="black", s=14, zorder=3, label="actual")
        ax.set_ylabel(name, fontsize=9); ax.legend(loc="upper left", fontsize=8)
    axes[0].set_title("Jhapa, June-October 2024: forecasts vs actual incidents (setting B)")
    plt.tight_layout(); plt.savefig(FIG / "08_jhapa_2024_three_models.png", dpi=150); plt.close()

    # ---- figure 09: value of the rain outlook (A vs B) for each learned model
    fig, ax = plt.subplots(figsize=(8, 4))
    a = comp[comp.setting.str.startswith("A")].set_index("model")["AUC"]
    bb = comp[comp.setting.str.startswith("B")].set_index("model")["AUC"]
    order = [n for n, _ in MODELS]
    x = np.arange(len(order))
    ax.bar(x - 0.2, a[order], 0.4, color="#b0b0b0", label="A: history only")
    ax.bar(x + 0.2, bb[order], 0.4, color="#1f4e79", label="B: with rain outlook")
    for i, n in enumerate(order):
        ax.text(i - 0.2, a[n] + 0.01, f"{a[n]:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.2, bb[n] + 0.01, f"{bb[n]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(short); ax.set_ylim(0.5, 1.0); ax.set_ylabel("AUC")
    ax.set_title("Effect of the rain outlook on each model (test AUC)"); ax.legend()
    plt.tight_layout(); plt.savefig(FIG / "09_rain_outlook_effect.png", dpi=150); plt.close()

    pd.set_option("display.width", 250)
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
