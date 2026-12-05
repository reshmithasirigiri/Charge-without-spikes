
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

# 1. Load and prepare historical data
history = pd.read_csv("kit/data/history.csv")
cleaned = pd.read_csv("out/part1_clean.csv")

history = history.merge(
    cleaned[["row_id", "kwh"]],
    on="row_id",
    how="left",
    validate="one_to_one"
)

history["date"] = pd.to_datetime(history["date"])
history = history.dropna(subset=["kwh"]).copy()

history["weekday"] = history["date"].dt.day_of_week
history["month"] = history["date"].dt.month

# 2. Split chronologically: first 80% of dates for training
dates = sorted(history["date"].unique())
split_index = int(len(dates) * 0.8)
cutoff = dates[split_index]

train = history[history["date"] < cutoff].copy()
test = history[history["date"] >= cutoff].copy()

print("Training rows:", len(train))
print("Validation rows:", len(test))
print("Validation starts:", cutoff)

# 3. Prepare features
features = [
    "hub_id",
    "hour",
    "weekday",
    "month",
    "outside_temp_c",
    "holiday",
    "fleet_event"
]

combined = pd.concat(
    [train[features], test[features]],
    ignore_index=True
)

combined = pd.get_dummies(
    combined,
    columns=["hub_id"],
    dtype=int
)

X_train = combined.iloc[:len(train)]
X_test = combined.iloc[len(train):]

y_train = train["kwh"]
y_test = test["kwh"].to_numpy()

# 4. Train P50 and P90 models
models = {}

for quantile in [0.50, 0.90]:
    model = GradientBoostingRegressor(
        loss="quantile",
        alpha=quantile,
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)
    models[quantile] = model

p50 = models[0.50].predict(X_test)
p90 = models[0.90].predict(X_test)
p90 = np.maximum(p90, p50)

# 5. Calculate pinball loss
def pinball_loss(actual, predicted, quantile):
    error = actual - predicted
    return np.mean(
        np.maximum(
            quantile * error,
            (quantile - 1) * error
        )
    )

# 6. Calculate Part 2-style baseline
baseline_groups = {}

for key, group in train.groupby(["hub_id", "weekday", "hour"]):
    baseline_groups[key] = group.sort_values("date")

baseline_predictions = []

for _, row in test.iterrows():
    key = (row["hub_id"], row["weekday"], row["hour"])
    previous = history[
        (history["hub_id"] == row["hub_id"]) &
        (history["weekday"] == row["weekday"]) &
        (history["hour"] == row["hour"]) &
        (history["date"] < row["date"])
    ].sort_values("date")

    last_four = previous["kwh"].tail(4)

    if len(last_four) == 4:
        baseline_predictions.append(last_four.mean())
    else:
        baseline_predictions.append(np.nan)

baseline = np.array(baseline_predictions)
valid = ~np.isnan(baseline)

# 7. Report model performance
print("\n--- MODEL VALIDATION ---")

print("P50 pinball loss:",
      round(pinball_loss(y_test, p50, 0.50), 4))

print("P90 pinball loss:",
      round(pinball_loss(y_test, p90, 0.90), 4))

# Test a hybrid forecast
hybrid_p50 = baseline[valid]
hybrid_p90 = np.maximum(p90[valid], hybrid_p50)

hybrid_coverage = np.mean(y_test[valid] <= hybrid_p90) * 100

print("\n--- HYBRID MODEL VALIDATION ---")

print("Hybrid P50 pinball loss:",
      round(pinball_loss(y_test[valid], hybrid_p50, 0.50), 4))

print("Hybrid P90 pinball loss:",
      round(pinball_loss(y_test[valid], hybrid_p90, 0.90), 4))

print("Hybrid P90 coverage:",
      round(hybrid_coverage, 2), "%")
print("\n--- BASELINE COMPARISON ---")

print("Baseline valid rows:", valid.sum())

print("Baseline P50 pinball loss:",
      round(pinball_loss(y_test[valid], baseline[valid], 0.50), 4))

print("Model P50 pinball loss on same rows:",
      round(pinball_loss(y_test[valid], p50[valid], 0.50), 4))
