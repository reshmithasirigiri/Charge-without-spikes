
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def optimize_one_day(demand, capacity, max_power):
    """Find battery moves that minimize the forecast daily peak."""

    hours = len(demand)
    if hours != 24:
        raise ValueError(f"Expected 24 hourly readings, got {hours}")

    # Variables:
    # 0–23: battery_kw
    # 24–47: stored energy after each hour
    # 48: maximum grid demand (peak)
    num_vars = 2 * hours + 1
    peak_index = 2 * hours

    objective = np.zeros(num_vars)
    objective[peak_index] = 1

    # Grid demand must not exceed the optimized peak.
    A_ub = np.zeros((hours, num_vars))
    b_ub = -np.asarray(demand, dtype=float)

    for t in range(hours):
        A_ub[t, t] = 1
        A_ub[t, peak_index] = -1

    # Energy after each hour = previous energy + battery_kw.
    A_eq = np.zeros((hours + 1, num_vars))
    b_eq = np.zeros(hours + 1)

    for t in range(hours):
        A_eq[t, hours + t] = 1
        A_eq[t, t] = -1

        if t > 0:
            A_eq[t, hours + t - 1] = -1

    # Require the battery to finish the day empty.
    A_eq[hours, hours + hours - 1] = 1

    bounds = []

    for t in range(hours):
        # Discharging cannot exceed demand; charging cannot exceed power.
        bounds.append((-min(max_power, demand[t]), max_power))

    for _ in range(hours):
        bounds.append((0, capacity))

    bounds.append((0, None))

    result = linprog(
        objective,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(f"Battery optimization failed: {result.message}")

    return result.x[:hours]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="kit/data")
    parser.add_argument("--out", default="out")
    args = parser.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    upcoming = pd.read_csv(data_dir / "upcoming.csv")
    forecasts = pd.read_csv(out_dir / "part3_forecast.csv")
    batteries = pd.read_csv(data_dir / "batteries.csv")

    schedule = upcoming.merge(
        forecasts[["row_id", "p90_kwh"]],
        on="row_id",
        how="inner",
        validate="one_to_one",
    )

    schedule = schedule.merge(
        batteries,
        on="hub_id",
        how="left",
        validate="many_to_one",
    )

    if schedule[["p90_kwh", "capacity_kwh", "max_power_kw"]].isna().any().any():
        raise ValueError("Missing forecast or battery information.")

    schedule["date"] = pd.to_datetime(schedule["date"]).dt.date
    schedule = schedule.sort_values(["hub_id", "date", "hour"])

    output_rows = []

    for (hub_id, date), group in schedule.groupby(
        ["hub_id", "date"], sort=True
    ):
        group = group.sort_values("hour")

        if group["hour"].tolist() != list(range(24)):
            raise ValueError(f"{hub_id} on {date} does not have hours 0–23.")

        demand = group["p90_kwh"].to_numpy(dtype=float)
        capacity = float(group["capacity_kwh"].iloc[0])
        max_power = float(group["max_power_kw"].iloc[0])

        moves = optimize_one_day(demand, capacity, max_power)

        output_rows.extend(
            {
                "hub_id": hub_id,
                "date": date,
                "hour": int(hour),
                "battery_kw": float(move),
            }
            for hour, move in zip(group["hour"], moves)
        )

    result = pd.DataFrame(output_rows)
    result.to_csv(
        out_dir / "part4_battery.csv",
        index=False,
        float_format="%.6f",
    )

    print(f"Saved {len(result)} battery decisions.")
    print(f"Hub-days optimized: {schedule.groupby(['hub_id', 'date']).ngroups}")


if __name__ == "__main__":
    main()
