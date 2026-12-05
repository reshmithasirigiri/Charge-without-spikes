
from pathlib import Path

import numpy as np
import pandas as pd

data_dir = Path("kit/data")
out_dir = Path("out")

upcoming = pd.read_csv(data_dir / "upcoming.csv")
forecasts = pd.read_csv(out_dir / "part3_forecast.csv")
batteries = pd.read_csv(data_dir / "batteries.csv")
moves = pd.read_csv(out_dir / "part4_battery.csv")

check = upcoming.merge(
    forecasts[["row_id", "p90_kwh"]],
    on="row_id",
    validate="one_to_one",
)

check = check.merge(
    moves,
    on=["hub_id", "date", "hour"],
    validate="one_to_one",
)

check = check.merge(
    batteries,
    on="hub_id",
    validate="many_to_one",
)

check = check.sort_values(["hub_id", "date", "hour"])

check["stored_kwh"] = check.groupby(
    ["hub_id", "date"]
)["battery_kw"].cumsum()

check["grid_kw"] = check["p90_kwh"] + check["battery_kw"]

print("Total decisions:", len(check))
print("Hub-days:", check.groupby(["hub_id", "date"]).ngroups)
print("Missing values:", check.isna().sum().sum())

print("\nConstraint checks:")
print("Power limit violations:",
      (check["battery_kw"].abs() > check["max_power_kw"] + 1e-5).sum())

print("Capacity violations:",
      ((check["stored_kwh"] < -1e-5) |
       (check["stored_kwh"] > check["capacity_kwh"] + 1e-5)).sum())

print("Negative grid draw:",
      (check["grid_kw"] < -1e-5).sum())

final_energy = check.groupby(["hub_id", "date"])["stored_kwh"].last()
print("Days not ending empty:",
      (final_energy.abs() > 1e-5).sum())

print("\nFirst 10 decisions:")
print(check[["hub_id", "date", "hour", "battery_kw",
             "stored_kwh", "grid_kw"]].head(10).to_string(index=False))
daily = check.groupby(["hub_id", "date"])

print("\nHighest forecast grid peaks:")
print(
    daily["grid_kw"].max()
    .sort_values(ascending=False)
    .head(10)
)

first_day = check[
    (check["hub_id"] == "CH1") &
    (check["date"].astype(str) == "2026-05-31")
]

print("\nCH1 first day — forecast and battery schedule:")
print(
    first_day[
        ["hour", "p90_kwh", "battery_kw", "stored_kwh", "grid_kw"]
    ].to_string(index=False)
)
daily = check.groupby(["hub_id", "date"])

comparison = daily.agg(
    peak_without_battery=("p90_kwh", "max"),
    peak_with_battery=("grid_kw", "max"),
)

comparison["peak_reduction_kw"] = (
    comparison["peak_without_battery"]
    - comparison["peak_with_battery"]
)

print("\nBattery peak reduction:")
print(comparison.describe().round(2))

print(
    "\nDays with reduced peak:",
    (comparison["peak_reduction_kw"] > 0.01).sum(),
    "out of",
    len(comparison),
)