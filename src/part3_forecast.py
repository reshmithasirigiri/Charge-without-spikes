
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


def main():
    parser = argparse.ArgumentParser(
        description="Generate P50 and P90 demand forecasts"
    )
    parser.add_argument("--data", type=Path, default=Path("kit/data"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Load historical and upcoming data
    history = pd.read_csv(args.data / "history.csv")
    cleaned = pd.read_csv(args.out / "part1_clean.csv")
    upcoming = pd.read_csv(args.data / "upcoming.csv")

    # 2. Attach cleaned demand values to historical records
    history = history.merge(
        cleaned[["row_id", "kwh"]],
        on="row_id",
        how="left",
        validate="one_to_one"
    )

    # Invalid historical readings cannot be training targets
    history = history.dropna(subset=["kwh"]).copy()

    # 3. Create date-based features
    history["date"] = pd.to_datetime(history["date"])
    upcoming["date"] = pd.to_datetime(upcoming["date"])

    for df in [history, upcoming]:
        df["weekday"] = df["date"].dt.day_of_week
        df["month"] = df["date"].dt.month

    # 4. Select features available in both datasets
    features = [
        "hub_id",
        "hour",
        "weekday",
        "month",
        "outside_temp_c",
        "holiday",
        "fleet_event"
    ]

    # Combine before encoding to ensure identical columns
    combined = pd.concat(
        [history[features], upcoming[features]],
        ignore_index=True
    )

    combined = pd.get_dummies(
        combined,
        columns=["hub_id"],
        dtype=int
    )

    X_train = combined.iloc[:len(history)]
    X_upcoming = combined.iloc[len(history):]

    y_train = history["kwh"]

    # 5. Train P90 quantile model
    p90_model = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.90,
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    p90_model.fit(X_train, y_train)

    # 6. Generate P90 predictions
    p90 = p90_model.predict(X_upcoming)

    # 7. Use Part 2 baseline as P50
    baseline = pd.read_csv(args.out / "part2_baseline.csv")

    result = upcoming[["row_id"]].merge(
        baseline[["row_id", "baseline_kwh"]],
        on="row_id",
        how="left",
        validate="one_to_one"
    )

    p50 = result["baseline_kwh"].to_numpy()

    # Ensure P90 is never lower than P50
    p90 = np.maximum(p90, p50)

    # 8. Create final output
    result = pd.DataFrame({
        "row_id": upcoming["row_id"],
        "p50_kwh": p50,
        "p90_kwh": p90
    })

    result[["p50_kwh", "p90_kwh"]] = (
        result[["p50_kwh", "p90_kwh"]].round(2)
    )

    result.to_csv(
        args.out / "part3_forecast.csv",
        index=False,
        float_format="%.2f"
    )

    print("Part 3 hybrid forecast generated successfully!")
    print(result.head())
    print("Total predictions:", len(result))
    print("Missing predictions:", result.isna().sum().to_dict())
    print("P90 below P50:", (result["p90_kwh"] < result["p50_kwh"]).sum())


if __name__ == "__main__":
    main()
