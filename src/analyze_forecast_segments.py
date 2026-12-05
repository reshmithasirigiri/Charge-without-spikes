
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor


# Load data
history = pd.read_csv("kit/data/history.csv")
cleaned = pd.read_csv("out/part1_clean.csv")
hubs = pd.read_csv("kit/data/hubs.csv")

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

# Chronological 80:20 split
dates = sorted(history["date"].unique())
cutoff = dates[int(len(dates) * 0.8)]

train = history[history["date"] < cutoff].copy()
test = history[history["date"] >= cutoff].copy()

# Train P90 model
features = [
    "hub_id", "hour", "weekday", "month",
    "outside_temp_c", "holiday", "fleet_event"
]

combined = pd.concat(
    [train[features], test[features]],
    ignore_index=True
)

combined = pd.get_dummies(
    combined, columns=["hub_id"], dtype=int
)

X_train = combined.iloc[:len(train)]
X_test = combined.iloc[len(train):]

model = GradientBoostingRegressor(
    loss="quantile",
    alpha=0.90,
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

model.fit(X_train, train["kwh"])
p90_model = model.predict(X_test)

# Calculate rolling baseline for P50
baseline = []

for _, row in test.iterrows():
    previous = history[
        (history["hub_id"] == row["hub_id"]) &
        (history["weekday"] == row["weekday"]) &
        (history["hour"] == row["hour"]) &
        (history["date"] < row["date"])
    ].sort_values("date")

    last_four = previous["kwh"].tail(4)
    baseline.append(last_four.mean() if len(last_four) == 4 else np.nan)

results = test[
    ["row_id", "hub_id", "hour", "kwh"]
].copy()

results["p50"] = baseline
results["p90"] = np.maximum(p90_model, results["p50"])
results = results.dropna(subset=["p50"]).copy()

results = results.merge(
    hubs[["hub_id", "kind"]],
    on="hub_id",
    how="left",
    validate="many_to_one"
)

# Pinball loss per row
def pinball(actual, predicted, q):
    error = actual - predicted
    return np.maximum(q * error, (q - 1) * error)

results["p50_loss"] = pinball(
    results["kwh"], results["p50"], 0.50
)

results["p90_loss"] = pinball(
    results["kwh"], results["p90"], 0.90
)

print("\n--- PERFORMANCE BY HUB TYPE ---")
print(
    results.groupby("kind")
    .agg(
        rows=("row_id", "count"),
        p50_loss=("p50_loss", "mean"),
        p90_loss=("p90_loss", "mean")
    )
    .round(4)
    .sort_values("p50_loss", ascending=False)
)

print("\n--- PERFORMANCE BY HOUR ---")
print(
    results.groupby("hour")
    .agg(
        rows=("row_id", "count"),
        p50_loss=("p50_loss", "mean"),
        p90_loss=("p90_loss", "mean")
    )
    .round(4)
    .sort_values("p50_loss", ascending=False)
)

print("\n--- WORST HUB TYPE ---")
print(
    results.groupby("kind")["p50_loss"]
    .mean().idxmax()
)

print("\n--- WORST HOUR ---")
print(
    results.groupby("hour")["p50_loss"]
    .mean().idxmax()
)
