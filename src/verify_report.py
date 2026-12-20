"""
Step 4 - Cross-verification.
Recomputes every number quoted in the report, independently of prepare_data.py / eda.py where
possible (straight from the raw downloads), and checks it against the stated value.
Prints PASS / FAIL per check and exits with an error if anything fails.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "outputs" / "results"
D3 = ["Jhapa", "Morang", "Sunsari"]
fails = []


def check(name, actual, expected, tol=0.0):
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        ok = bool(actual == expected)
    else:
        ok = abs(actual - expected) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: computed={actual!r} report={expected!r}")
    if not ok:
        fails.append(name)


# ------------------------------------------------ section 2: data sources (raw files only)
raw = pd.read_csv(RAW / "bipad_incidents_flood_heavyrain.csv")
check("columns", raw.shape[1], 32)
raw["date"] = pd.to_datetime(raw["Incident on"])
check("national rows", len(raw), 4672)
check("Flood rows", int((raw["Hazard"] == "Flood").sum()), 2052)
check("Heavy Rainfall rows", int((raw["Hazard"] == "Heavy Rainfall").sum()), 2620)
check("all verified", bool((raw["Verified"] == "Yes").all()), True)
check("districts", raw["District"].nunique(), 77)
check("first date", str(raw["date"].min().date()), "2016-05-01")
check("last date", str(raw["date"].max().date()), "2025-10-30")
fl = raw[raw["Hazard"] == "Flood"]["District"].value_counts()
check("top flood districts", list(fl.index[:3]), D3)
check("Jhapa/Morang/Sunsari Flood counts", [int(fl[d]) for d in D3], [120, 105, 80])
check("loss missing share %", round(raw["Total estimated loss (NPR)"].isna().mean() * 100, 1), 66.5)
st = raw[raw["District"].isin(D3)].copy()
check("study incidents", len(st), 378)
check("study incidents by district", [int((st["District"] == d).sum()) for d in D3], [155, 121, 102])

rain = {}
for d in D3:
    lines = open(RAW / f"{d.lower()}_rain.csv").read().splitlines()
    k = lines.index("-END HEADER-") + 1
    r = pd.read_csv(RAW / f"{d.lower()}_rain.csv", skiprows=k)
    r["date"] = pd.to_datetime(r["YEAR"].astype(str), format="%Y") + pd.to_timedelta(r["DOY"] - 1, unit="D")
    check(f"{d} daily rows", len(r), 3592)
    check(f"{d} no -999", int((r[["PRECTOTCORR", "T2M", "RH2M"]] == -999).sum().sum()), 0)
    check(f"{d} rain range", (str(r["date"].min().date()), str(r["date"].max().date())), ("2016-01-01", "2025-10-31"))
    rain[d] = r.set_index("date")["PRECTOTCORR"]
for d, (lat, lon) in {"Jhapa": ("26.54", "88.09"), "Morang": ("26.45", "87.27"), "Sunsari": ("26.61", "87.15")}.items():
    head = open(RAW / f"{d.lower()}_rain.csv").read(600)
    check(f"{d} coordinates in file header", (lat in head) and (lon in head), True)

# ------------------------------------------------ section 3: EDA, recomputed from raw (not from the panel)
st["week"] = st["date"] - pd.to_timedelta(st["date"].dt.weekday, unit="D")
start, last_week = pd.Timestamp("2016-05-02"), pd.Timestamp("2025-10-20")
weeks = pd.date_range(start, last_week, freq="7D")
check("weeks per district", len(weeks), 495)
cnt = st.groupby(["District", "week"]).size()
grid = pd.Series(0, index=pd.MultiIndex.from_product([D3, weeks]))
grid.loc[cnt.index] = cnt.values
check("all incidents inside the grid", int(grid.sum()), 378)
check("district-weeks", len(grid), 1485)
check("weeks with incident", int((grid > 0).sum()), 104)
check("% zero weeks", round((grid == 0).mean() * 100, 1), 93.0)
check("% weeks with incident", round((grid > 0).mean() * 100, 1), 7.0)
nz = grid[grid > 0]
check("median incidents in active week", float(nz.median()), 1.0)
check("mean incidents in active week", round(float(nz.mean()), 2), 3.63)
check("max week", (int(grid.max()), grid.idxmax()[0], str(grid.idxmax()[1].date())), (32, "Morang", "2017-08-07"))
top5 = grid.sort_values(ascending=False).head(5)
check("top 5 weeks", [(a, str(b.date()), int(v)) for (a, b), v in top5.items()],
      [("Morang", "2017-08-07", 32), ("Jhapa", "2024-09-23", 29), ("Jhapa", "2017-08-07", 23),
       ("Morang", "2019-07-08", 21), ("Jhapa", "2016-07-18", 19)])
# weekly sum Monday..Sunday
wk_rain = {d: rain[d].groupby(rain[d].index - pd.to_timedelta(rain[d].index.weekday, unit="D")).sum() for d in D3}
check("Jhapa rain week of 23 Sep 2024 (mm)", round(float(wk_rain["Jhapa"][pd.Timestamp("2024-09-23")])), 429)
for d, v in {"Jhapa": 2280, "Morang": 1612, "Sunsari": 1600}.items():
    pw = wk_rain[d][(wk_rain[d].index >= start) & (wk_rain[d].index <= last_week)]
    ann = pw.groupby(pw.index.year).sum().loc[2017:2024].mean()
    check(f"{d} mean annual rain 2017-2024", round(float(ann), -0), v, tol=0.5)

g = grid.reset_index(); g.columns = ["district", "week", "n"]
yearly = g.groupby(g["week"].dt.year)["n"].sum()
check("incidents per year", yearly.astype(int).tolist(), [76, 76, 9, 55, 15, 8, 12, 18, 66, 43])
mon = g.groupby(g["week"].dt.month)["n"].sum()
share = mon / mon.sum() * 100
check("% Jun-Sep", round(float(share.loc[6:9].sum()), 1), 95.8)
check("% Jul / Aug / Sep / Jun", [round(float(share[m]), 1) for m in [7, 8, 9, 6]], [41.0, 24.3, 17.7, 12.7])
check("no incidents Nov-Mar", int(mon.reindex([11, 12, 1, 2, 3], fill_value=0).sum()), 0)

g["rain"] = [float(wk_rain[d][w]) for d, w in zip(g["district"], g["week"])]
low = g[g["rain"] < 25]; high = g[g["rain"] >= 300]
check("weeks <25 mm with incident", (int((low["n"] > 0).sum()), len(low)), (4, 884))
check("weeks >=300 mm with incident", (int((high["n"] > 0).sum()), len(high)), (9, 11))
g = g.sort_values(["district", "week"])
r0 = np.corrcoef(g["rain"], g["n"])[0, 1]
lag1 = g.groupby("district")["rain"].shift(1); m = lag1.notna()
r1 = np.corrcoef(lag1[m], g.loc[m, "n"])[0, 1]
check("r same week", round(r0, 2), 0.46)
check("r one week earlier", round(r1, 2), 0.11)
for k in [2, 3, 4]:
    lk = g.groupby("district")["rain"].shift(k); mk = lk.notna()
    check(f"r {k} weeks earlier <= 0.10", round(np.corrcoef(lk[mk], g.loc[mk, "n"])[0, 1], 2) <= 0.10, True)

st["houses"] = st["House affected"] + st["House destroyed"]
hy = st.groupby(st["date"].dt.year).agg(n=("houses", "size"), w=("houses", lambda x: int((x > 0).sum())), h=("houses", "sum"))
check("house table: incidents", hy["n"].tolist(), [76, 76, 9, 55, 15, 8, 12, 18, 66, 43])
check("house table: with houses", hy["w"].tolist(), [18, 29, 3, 22, 7, 2, 3, 1, 2, 0])
check("house table: houses", hy["h"].astype(int).tolist(), [212, 5522, 25, 2237, 16, 9, 3, 3, 2, 0])
hw = st.groupby(["District", "week"])["houses"].sum()
check("district-weeks with any house figure", int((hw > 0).sum()), 35)
check("houses 2017+2019 / total", (int(hy.loc[[2017, 2019], "h"].sum()), int(hy["h"].sum())), (7759, 8029))
sep = st[(st["District"] == "Jhapa") & (st["week"] == pd.Timestamp("2024-09-23"))]
check("Jhapa 23 Sep 2024: incidents, houses", (len(sep), int(sep["houses"].sum())), (29, 0))
check("wet years 55-76, dry years 8-18",
      (int(yearly[[2016, 2017, 2019, 2024]].min()), int(yearly[[2016, 2017, 2019, 2024]].max()),
       int(yearly[[2018, 2020, 2021, 2022, 2023]].min()), int(yearly[[2018, 2020, 2021, 2022, 2023]].max())),
      (55, 76, 8, 18))

# ------------------------------------------------ section 4: split
info = json.load(open(RES / "run_info.json"))
sp = info["split"]
check("train", (sp["train"]["samples"], sp["train"]["incidents"], sp["train"]["weeks_with_incident"], sp["train"]["first_week"], sp["train"]["last_week"]), (1020, 238, 56, "2016-06-27", "2022-12-26"))
check("val", (sp["val"]["samples"], sp["val"]["incidents"], sp["val"]["weeks_with_incident"]), (156, 18, 5))
check("test", (sp["test"]["samples"], sp["test"]["incidents"], sp["test"]["weeks_with_incident"], sp["test"]["last_week"]), (285, 109, 39, "2025-10-20"))
check("samples total", sum(v["samples"] for v in sp.values()), 1461)
first8 = g.groupby("district").head(8)["n"].sum()
check("incidents only used as history", int(first8), 13)
check("365 forecast incidents", sp["train"]["incidents"] + sp["val"]["incidents"] + sp["test"]["incidents"], 365)
check("3 training weeks above 20 incidents", int(((g["week"] < pd.Timestamp("2023-01-01")) & (g["week"] >= pd.Timestamp("2016-06-27")) & (g["n"] > 20)).sum()), 3)

# ------------------------------------------------ sections 5-6: model facts
check("LSTM params B / A", (info["n_params_lstm"]["B"], info["n_params_lstm"]["A"]), (6755, 6691))
check("best epochs B", info["lstm_seed_spread_test"]["B"]["best_epochs"], [63, 67, 49, 70, 46])
check("best epochs A", info["lstm_seed_spread_test"]["A"]["best_epochs"], [96, 143, 184, 63, 89])

# ------------------------------------------------ section 7: results
M = pd.read_csv(RES / "metrics.csv")
def row(s, mdl, split="test"):
    return M[(M.setting == s) & (M.model == mdl) & (M.split == split)].iloc[0]
A_, Q = 39, 246
expected = {  # (setting, model): pinball, pinball_q90, AUC, flagged, false alarms, within P90, sum P90
    ("B", "Quantile LSTM"): (0.0533, 0.0722, 0.899, 22, 18, 38, 104),
    ("B", "Quantile gradient boosting"): (0.0552, 0.0778, 0.770, 20, 31, 41, 170),
    ("B", "Seasonal climatology"): (0.0584, 0.0875, 0.726, 25, 47, 32, 134),
    ("A", "Quantile gradient boosting"): (0.0580, None, 0.733, 25, 41, 33, None),
    ("A", "Seasonal climatology"): (0.0584, None, 0.726, 25, 47, 32, None),
    ("A", "Quantile LSTM"): (0.0633, None, 0.793, 12, 17, 21, None),
}
for (s, mdl), (pb, p90, auc, det, fa, cov, s90) in expected.items():
    r = row(s, mdl)
    check(f"{s} {mdl} pinball", round(r.pinball_log, 4), pb)
    if p90 is not None:
        check(f"{s} {mdl} pinball P90", round(r.pinball_q90, 4), p90)
        check(f"{s} {mdl} sum P90", int(r.sum_P90), s90)
    check(f"{s} {mdl} AUC", round(r.AUC_P90, 3), auc)
    check(f"{s} {mdl} flagged", int(round(r.detection_rate * A_)), det)
    check(f"{s} {mdl} false alarms", int(round(r.false_alarm_rate * Q)), fa)
    check(f"{s} {mdl} within P90", int(round(r.incidents_covered_by_P90 * 109)), cov)
check("SVR AUC B / A", (round(row("B", "LSTM-SVR hybrid").AUC_P90, 3), round(row("A", "LSTM-SVR hybrid").AUC_P90, 3)), (0.714, 0.588))
check("LSTM B MAE P50 vs zero", (round(row("B", "Quantile LSTM").MAE_P50, 3), round(row("B", "Zero forecast").MAE_P50, 3)), (0.381, 0.382))
check("LSTM B coverage", round(row("B", "Quantile LSTM").coverage_P10_P90 * 100, 1), 91.6)
check("LSTM B weeks covered", int(round(row("B", "Quantile LSTM").coverage_P10_P90 * 285)), 261)
check("val pinball LSTM A/B, GBM A/B, clim",
      tuple(round(row(s, mm, "val").pinball_log, 4) for s, mm in [("A", "Quantile LSTM"), ("B", "Quantile LSTM"),
            ("A", "Quantile gradient boosting"), ("B", "Quantile gradient boosting"), ("A", "Seasonal climatology")]),
      (0.0139, 0.0151, 0.0165, 0.0195, 0.0173))

T = pd.read_csv(RES / "test_predictions.csv", parse_dates=["week"])
act = T[T.incidents > 0]
check("flood weeks inside P10-P90 (LSTM B)", int(((act.incidents >= act.lstmB_p10.round()) & (act.incidents <= act.lstmB_p90.round())).sum()), 15)
check("rounded P10 is 0 every week (LSTM B)", int((T.lstmB_p10.round() > 0).sum()), 0)
def at(d, w, c):
    return float(T[(T.district == d) & (T.week == pd.Timestamp(w))][c].iloc[0])
check("Jhapa 23 Sep 2024 actual / P90 LSTM B", (int(at("Jhapa", "2024-09-23", "incidents")), round(at("Jhapa", "2024-09-23", "lstmB_p90"), 1)), (29, 3.4))
check("Jhapa 23 Sep 2024 GBM B / clim P90", (round(at("Jhapa", "2024-09-23", "gbmB_p90"), 1), round(at("Jhapa", "2024-09-23", "climA_p90"), 1)), (6.8, 0.0))
check("Morang 23 Sep 2024 actual / P90", (int(at("Morang", "2024-09-23", "incidents")), round(at("Morang", "2024-09-23", "lstmB_p90"), 1)), (4, 2.0))
check("29 Sep 2025 Jhapa/Morang actual", (int(at("Jhapa", "2025-09-29", "incidents")), int(at("Morang", "2025-09-29", "incidents"))), (9, 10))
check("29 Sep 2025 rain", (round(at("Jhapa", "2025-09-29", "rain_sum_mm")), round(at("Morang", "2025-09-29", "rain_sum_mm"))), (119, 106))
check("29 Sep 2025 P90", (round(at("Jhapa", "2025-09-29", "lstmB_p90"), 1), round(at("Morang", "2025-09-29", "lstmB_p90"), 1)), (0.4, 0.7))
j = T[(T.district == "Jhapa") & T.week.between("2024-06-01", "2024-07-31") & (T.incidents > 0)]
check("Jhapa Jun-Jul 2024: flood weeks, min/max incidents", (len(j), int(j.incidents.min()), int(j.incidents.max())), (5, 1, 3))
check("Jhapa Jun-Jul 2024: weeks flagged by P90", int((j.lstmB_p90.round() >= 1).sum()), 4)
check("Jhapa 10 Jun 2024 missed: actual, P90", (int(at("Jhapa", "2024-06-10", "incidents")), round(at("Jhapa", "2024-06-10", "lstmB_p90"), 2)), (2, 0.25))
jj = T[(T.district == "Jhapa") & T.week.between("2024-06-17", "2024-07-08")]
check("Jhapa P90 range 1.6-12.0 (weeks 17 Jun-8 Jul)", (round(jj.lstmB_p90.min(), 1), round(jj.lstmB_p90.max(), 1)), (1.6, 12.0))
sB = info["lstm_seed_spread_test"]["B"]
check("seed pinball range", (round(sB["pinball_log"]["min"], 4), round(sB["pinball_log"]["max"], 4)), (0.0514, 0.0549))
check("seed flagged range", (int(round(sB["detection_rate"]["min"] * 39)), int(round(sB["detection_rate"]["max"] * 39))), (17, 23))
check("seed coverage range %", (round(sB["coverage_P10_P90"]["min"] * 100, 1), round(sB["coverage_P10_P90"]["max"] * 100, 1)), (90.9, 91.9))
check("worst seed still better than GBM B", sB["pinball_log"]["max"] < row("B", "Quantile gradient boosting").pinball_log, True)

# ------------------------------------------------ head-to-head comparison file (compare_models.py)
C = pd.read_csv(RES / "model_comparison_test.csv")
def crow(s, mdl):
    return C[(C.setting.str.startswith(s)) & (C.model == mdl)].iloc[0]
for s, mdl, fl_, fa_, cov_ in [("B", "Quantile LSTM", "22 of 39", "18 of 246", "38 of 109"),
                                ("B", "Quantile gradient boosting", "20 of 39", "31 of 246", "41 of 109"),
                                ("B", "Seasonal climatology", "25 of 39", "47 of 246", "32 of 109"),
                                ("A", "Quantile LSTM", "12 of 39", "17 of 246", "21 of 109"),
                                ("A", "Quantile gradient boosting", "25 of 39", "41 of 246", "33 of 109")]:
    r = crow(s, mdl)
    check(f"comparison file {s} {mdl}", (r.flood_weeks_flagged, r.quiet_weeks_flagged, r.incidents_within_alert_level), (fl_, fa_, cov_))
check("SVR B flagged / quiet flagged", (crow("B", "LSTM-SVR hybrid").flood_weeks_flagged, crow("B", "LSTM-SVR hybrid").quiet_weeks_flagged), ("1 of 39", "0 of 246"))
check("SVR A flagged / quiet flagged", (crow("A", "LSTM-SVR hybrid").flood_weeks_flagged, crow("A", "LSTM-SVR hybrid").quiet_weeks_flagged), ("1 of 39", "1 of 246"))
check("SVR B max point forecast", round(float(T.svrB_p50.max()), 2), 0.58)
check("SVR A max point forecast", round(float(T.svrA_p50.max()), 2), 0.60)
check("SVR B RMSE lowest of all", round(row("B", "LSTM-SVR hybrid").RMSE_P50, 3), 1.983)
check("Q-GBM B P90 Jhapa 1 Jul 2024", round(at("Jhapa", "2024-07-01", "gbmB_p90"), 1), 25.3)
check("Q-LSTM B P90 Jhapa 1 Jul 2024", round(at("Jhapa", "2024-07-01", "lstmB_p90"), 1), 12.0)
check("SVR B Jhapa 1 Jul 2024", round(at("Jhapa", "2024-07-01", "svrB_p50"), 1), 0.3)
check("SVR B Jhapa 23 Sep 2024", round(at("Jhapa", "2024-09-23", "svrB_p50"), 2), 0.29)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
