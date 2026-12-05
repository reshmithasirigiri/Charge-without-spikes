
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

# 1. Load historical and upcoming data
history = pd.read_csv("kit/data/history.csv")
cleaned = pd.read_csv("out/part1_clean.csv")
upcoming = pd.read_csv("kit/data/upcoming.csv")

# 2. Attach cleaned demand values to historical records
history = history.merge(
    cleaned[["row_id", "kwh"]],
    on="row_id",
    how="left",
    validate="one_to_one"
)

# Invalid historical readings cannot be used as training targets
history = history.dropna(subset=["kwh"]).copy()

# 3. Create date-based features
history["date"] = pd.to_datetime(history["date"])
upcoming["date"] = pd.to_datetime(upcoming["date"])

for df in [history, upcoming]:
    df["weekday"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month

# 4. Select features available for both datasets
features = [
    "hub_id",
    "hour",
    "weekday",
    "month",
    "outside_temp_c",
    "holiday",
    "fleet_event"
]

# Combine before encoding so both datasets get identical columns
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

# 5. Train P50 model
p50_model = GradientBoostingRegressor(
    loss="quantile",
    alpha=0.50,
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

p50_model.fit(X_train, y_train)

# 6. Train P90 model
p90_model = GradientBoostingRegressor(
    loss="quantile",
    alpha=0.90,
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

p90_model.fit(X_train, y_train)


# 7. Generate P90 predictions using the trained ML model
p90 = p90_model.predict(X_upcoming)

# 8. Use Part 2 baseline as P50
baseline = pd.read_csv("out/part2_baseline.csv")

result = upcoming[["row_id"]].merge(
    baseline[["row_id", "baseline_kwh"]],
    on="row_id",
    how="left",
    validate="one_to_one"
)

p50 = result["baseline_kwh"].to_numpy()

# P90 must not be lower than P50
p90 = p90.clip(min=p50)

# 9. Create and save final output
result = pd.DataFrame({
    "row_id": upcoming["row_id"],
    "p50_kwh": p50,
    "p90_kwh": p90
})

result[["p50_kwh", "p90_kwh"]] = (
    result[["p50_kwh", "p90_kwh"]].round(2)
)

result.to_csv("out/part3_forecast.csv", index=False)

print("Part 3 hybrid forecast generated successfully!")
print(result.head())
print("Total predictions:", len(result))
