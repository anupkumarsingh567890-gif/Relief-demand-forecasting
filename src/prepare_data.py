"""
Step 1 - Build the weekly district-level training table.

Inputs  (data/raw/):
  bipad_incidents_flood_heavyrain.csv  - BIPAD portal export (Flood + Heavy Rainfall, all Nepal)
  jhapa_rain.csv, morang_rain.csv, sunsari_rain.csv - NASA POWER daily point data

Output (data/processed/):
  weekly_panel.csv  - one row per district per week (Monday-Sunday)

Target: incidents = number of Flood / Heavy Rainfall incidents per district-week.
(houses = House affected + House destroyed is also kept, for the data analysis only.)
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

DISTRICTS = ["Jhapa", "Morang", "Sunsari"]
# Weeks run Monday-Sunday. The BIPAD export starts on 2016-05-01, so the panel
# starts on the first Monday after that; it ends on the last complete week
# before the rainfall data ends (2025-10-31).
PANEL_START = pd.Timestamp("2016-05-02")
PANEL_END = pd.Timestamp("2025-10-26")  # a Sunday


def load_rain(district: str) -> pd.DataFrame:
    path = RAW / f"{district.lower()}_rain.csv"
    # NASA POWER files carry a text header that ends with the line "-END HEADER-"
    with open(path) as f:
        skip = next(i for i, line in enumerate(f) if line.startswith("-END HEADER-")) + 1
    df = pd.read_csv(path, skiprows=skip)
    df["date"] = pd.to_datetime(df["YEAR"].astype(str), format="%Y") + pd.to_timedelta(df["DOY"] - 1, unit="D")
    df = df.replace(-999, np.nan)
    assert df[["PRECTOTCORR", "T2M", "RH2M"]].notna().all().all(), f"missing values in {path.name}"
    df["district"] = district
    return df[["district", "date", "PRECTOTCORR", "T2M", "RH2M"]]


def main():
    # ---------- incidents ----------
    inc = pd.read_csv(RAW / "bipad_incidents_flood_heavyrain.csv")
    inc["date"] = pd.to_datetime(inc["Incident on"])
    inc = inc[inc["District"].isin(DISTRICTS)].copy()
    inc["houses"] = inc["House affected"].fillna(0) + inc["House destroyed"].fillna(0)
    inc["deaths"] = inc["Total - People Death"].fillna(0)
    inc["week"] = inc["date"].dt.to_period("W-SUN").dt.start_time

    wk_inc = (inc.groupby(["District", "week"])
                 .agg(incidents=("Title", "size"), houses=("houses", "sum"), deaths=("deaths", "sum"))
                 .reset_index().rename(columns={"District": "district"}))

    # ---------- rainfall ----------
    rain = pd.concat([load_rain(d) for d in DISTRICTS])
    rain["week"] = rain["date"].dt.to_period("W-SUN").dt.start_time
    wk_rain = (rain.groupby(["district", "week"])
                   .agg(rain_sum=("PRECTOTCORR", "sum"), rain_max=("PRECTOTCORR", "max"),
                        t2m=("T2M", "mean"), rh=("RH2M", "mean"), n_days=("PRECTOTCORR", "size"))
                   .reset_index())

    # ---------- full grid: every district x every week ----------
    weeks = pd.date_range(PANEL_START, PANEL_END - pd.Timedelta(days=6), freq="W-MON")
    grid = pd.MultiIndex.from_product([DISTRICTS, weeks], names=["district", "week"]).to_frame(index=False)
    panel = (grid.merge(wk_rain, on=["district", "week"], how="left")
                 .merge(wk_inc, on=["district", "week"], how="left"))
    for c in ["incidents", "houses", "deaths"]:
        panel[c] = panel[c].fillna(0).astype(int)
    assert (panel["n_days"] == 7).all(), "every panel week must have 7 rainfall days"
    panel = panel.drop(columns="n_days")

    # seasonality and a 4-week antecedent rainfall total (soil saturation proxy)
    woy = panel["week"].dt.isocalendar().week.astype(int)
    panel["week_of_year"] = woy
    panel["woy_sin"] = np.sin(2 * np.pi * woy / 52.18)
    panel["woy_cos"] = np.cos(2 * np.pi * woy / 52.18)
    panel = panel.sort_values(["district", "week"]).reset_index(drop=True)
    panel["rain_4w"] = panel.groupby("district")["rain_sum"].transform(lambda s: s.rolling(4, min_periods=1).sum())
    panel["log_houses"] = np.log1p(panel["houses"])
    # Model target: weekly flood/heavy-rain incident count (see report section 3:
    # house-damage fields are almost empty after 2020, so they cannot be the target)
    panel["log_incidents"] = np.log1p(panel["incidents"])

    # sanity check: incidents inside the panel window are all accounted for
    in_window = inc[(inc["week"] >= weeks[0]) & (inc["week"] <= weeks[-1])]
    assert panel["houses"].sum() == in_window["houses"].sum()
    assert panel["incidents"].sum() == len(in_window)

    panel.to_csv(OUT / "weekly_panel.csv", index=False)
    print(f"weekly_panel.csv: {len(panel)} rows, {panel['week'].min().date()} to {panel['week'].max().date()}")
    print(f"incidents in window: {len(in_window)} of {len(inc)} for the 3 districts "
          f"(dropped: {len(inc) - len(in_window)} outside window)")


if __name__ == "__main__":
    main()
