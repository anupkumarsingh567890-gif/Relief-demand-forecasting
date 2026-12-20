"""
Step 2 - Exploratory data analysis.
Writes summary tables to outputs/results/eda_*.csv, eda_summary.json and figures to outputs/figures/.
Every number quoted in the report's data-analysis section comes from these files.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "outputs" / "results"
FIG = ROOT / "outputs" / "figures"
RES.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
DISTRICTS = ["Jhapa", "Morang", "Sunsari"]


def main():
    raw = pd.read_csv(ROOT / "data" / "raw" / "bipad_incidents_flood_heavyrain.csv")
    raw["date"] = pd.to_datetime(raw["Incident on"])
    raw["year"] = raw["date"].dt.year
    raw["houses"] = raw["House affected"] + raw["House destroyed"]
    p = pd.read_csv(ROOT / "data" / "processed" / "weekly_panel.csv", parse_dates=["week"])
    p["year"] = p["week"].dt.year
    p["month"] = p["week"].dt.month
    s = {}

    # ---- national export ----
    s["national_rows"] = len(raw)
    s["national_hazard_counts"] = raw["Hazard"].value_counts().to_dict()
    s["national_districts"] = int(raw["District"].nunique())
    s["national_date_min"] = str(raw["date"].min().date())
    s["national_date_max"] = str(raw["date"].max().date())
    s["national_top_flood_districts"] = raw[raw["Hazard"] == "Flood"]["District"].value_counts().head(5).to_dict()
    s["national_loss_missing_share"] = round(raw["Total estimated loss (NPR)"].isna().mean(), 3)

    # ---- study districts, incident level ----
    st = raw[raw["District"].isin(DISTRICTS)].copy()
    s["study_incidents"] = len(st)
    s["study_incidents_by_district"] = st["District"].value_counts().to_dict()
    s["study_hazard_counts"] = st["Hazard"].value_counts().to_dict()
    rec = (st.groupby("year")
             .agg(incidents=("Title", "size"),
                  incidents_with_houses=("houses", lambda x: int((x > 0).sum())),
                  houses=("houses", "sum"))
             .reset_index())
    rec.to_csv(RES / "eda_house_recording_by_year.csv", index=False)

    # ---- weekly panel ----
    s["panel_rows"] = len(p)
    s["panel_weeks_per_district"] = int(len(p) / 3)
    s["panel_week_min"] = str(p["week"].min().date())
    s["panel_week_max"] = str(p["week"].max().date())
    s["share_weeks_zero_incidents"] = round((p["incidents"] == 0).mean(), 4)
    s["weeks_with_incidents"] = int((p["incidents"] > 0).sum())
    s["share_weeks_zero_houses"] = round((p["houses"] == 0).mean(), 4)
    s["weeks_with_houses"] = int((p["houses"] > 0).sum())
    s["max_weekly_incidents"] = int(p["incidents"].max())
    top = p.sort_values("incidents", ascending=False).head(5)
    s["top_incident_weeks"] = [
        {"district": r.district, "week": str(r.week.date()), "incidents": int(r.incidents),
         "rain_sum_mm": round(r.rain_sum, 1)} for r in top.itertuples()]
    nz = p.loc[p["incidents"] > 0, "incidents"]
    s["nonzero_incident_week_median"] = float(nz.median())
    s["nonzero_incident_week_mean"] = round(float(nz.mean()), 2)

    yearly = p.groupby(["year", "district"])["incidents"].sum().unstack()[DISTRICTS]
    yearly.to_csv(RES / "eda_incidents_by_year.csv")

    # seasonality: incidents and rain by calendar month (week start month)
    seas = (p.groupby("month")
              .agg(incidents=("incidents", "sum"), mean_weekly_rain_mm=("rain_sum", "mean"))
              .reset_index())
    seas["share_of_incidents"] = (seas["incidents"] / seas["incidents"].sum()).round(4)
    seas.to_csv(RES / "eda_seasonality.csv", index=False)
    s["share_incidents_jun_sep"] = round(float(seas.loc[seas["month"].between(6, 9), "share_of_incidents"].sum()), 4)

    # rainfall -> incident relationship
    bins = [0, 25, 50, 100, 200, 300, 1000]
    labels = ["0-25", "25-50", "50-100", "100-200", "200-300", "300+"]
    p["rain_bin"] = pd.cut(p["rain_sum"], bins=bins, labels=labels, right=False)
    rb = (p.groupby("rain_bin", observed=False)
            .agg(weeks=("incidents", "size"),
                 weeks_with_incident=("incidents", lambda x: int((x > 0).sum())),
                 mean_incidents=("incidents", "mean"))
            .reset_index())
    rb["p_incident"] = (rb["weeks_with_incident"] / rb["weeks"]).round(4)
    rb["mean_incidents"] = rb["mean_incidents"].round(3)
    rb.to_csv(RES / "eda_rain_bins.csv", index=False)

    # lagged correlation: incidents in week t vs rainfall in week t-k (within district)
    lags = []
    for k in range(0, 5):
        lagged = p.groupby("district")["rain_sum"].shift(k)
        m = lagged.notna()
        lags.append({"lag_weeks": k,
                     "pearson_r": round(float(np.corrcoef(lagged[m], p.loc[m, "incidents"])[0, 1]), 3)})
    pd.DataFrame(lags).to_csv(RES / "eda_lag_correlation.csv", index=False)
    s["lag_correlation"] = lags

    # rainfall climate per district
    s["rain_annual_mean_mm"] = {}
    for d in DISTRICTS:
        q = p[(p["district"] == d) & (p["year"].between(2017, 2024))]
        s["rain_annual_mean_mm"][d] = round(float(q.groupby("year")["rain_sum"].sum().mean()), 0)
    s["rain_annual_mean_note"] = "full calendar years 2017-2024 from the weekly panel"

    with open(RES / "eda_summary.json", "w") as f:
        json.dump(s, f, indent=2, default=str)

    # ---------- figures ----------
    fig, ax = plt.subplots(figsize=(9, 4))
    yearly.plot(kind="bar", ax=ax, color=["#1f4e79", "#7f9fbf", "#c0c0c0"])
    ax.set_ylabel("Incidents per year"); ax.set_xlabel("")
    ax.set_title("Flood and heavy-rain incidents per year, by district (BIPAD)")
    plt.tight_layout(); plt.savefig(FIG / "01_incidents_by_year.png", dpi=150); plt.close()

    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.bar(seas["month"], seas["incidents"], color="#1f4e79")
    ax1.set_ylabel("Incidents (2016-2025)"); ax1.set_xlabel("Month")
    ax2 = ax1.twinx(); ax2.plot(seas["month"], seas["mean_weekly_rain_mm"], color="#c0504d", marker="o")
    ax2.set_ylabel("Mean weekly rainfall (mm)")
    ax1.set_title("Seasonality: incidents and rainfall by month")
    plt.tight_layout(); plt.savefig(FIG / "02_seasonality.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(rb["rain_bin"].astype(str), rb["p_incident"] * 100, color="#1f4e79")
    ax.set_xlabel("Weekly rainfall (mm)"); ax.set_ylabel("Weeks with >=1 incident (%)")
    ax.set_title("Chance of a flood incident rises steeply with weekly rainfall")
    plt.tight_layout(); plt.savefig(FIG / "03_rain_vs_incident.png", dpi=150); plt.close()

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, d in zip(axes, DISTRICTS):
        q = p[p["district"] == d]
        ax.bar(q["week"], q["incidents"], width=6, color="#1f4e79")
        ax.set_ylabel(d)
    axes[0].set_title("Weekly incidents per district (most weeks are zero)")
    plt.tight_layout(); plt.savefig(FIG / "04_weekly_series.png", dpi=150); plt.close()

    print(json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()
