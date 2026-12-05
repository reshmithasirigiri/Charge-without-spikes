# Technical Notes — Charge Without Spikes

## 1. Part 1: Data Cleaning

**Decision:** Convert all meter readings into kWh and treat non-positive or invalid readings as missing.

**Implementation:**
- Read meter values safely, allowing non-numeric entries.
- Convert Wh to kWh by dividing by 1,000.
- Convert missing, non-numeric, zero and negative readings to empty values.
- Round valid readings to two decimal places.

**Validation results:**
- Total historical rows: 28,800
- Valid readings: 28,500
- Invalid or missing readings: 300
- Negative readings in output: 0

**Reason:** Invalid readings should not influence historical averages or demand forecasts.

## 2. Part 2: Baseline Forecast

**Decision:** Use the mean of the latest four valid historical readings for the same hub, weekday and hour.

**Implementation:**
1. Match historical and upcoming rows using hub, weekday and hour.
2. Consider only historical readings before the forecast date.
3. Select the latest four valid readings.
4. Calculate their arithmetic mean.
5. Round the result to two decimal places.

**Validation results:**
- Upcoming predictions: 2,688
- Missing predictions: 0

**Reason:** This provides a simple, interpretable baseline that respects historical patterns without using future information.

## 3. Part 3: Probabilistic Forecasting

**Decision:** Use a hybrid approach:
- P50: The rolling baseline from Part 2.
- P90: A Gradient Boosting quantile regression model.

**P90 model configuration:**
- Loss: Quantile loss
- Quantile alpha: 0.90
- Number of estimators: 100
- Learning rate: 0.05
- Maximum tree depth: 3
- Random state: 42

**Features used:**
- Hub identifier
- Hour
- Weekday
- Month
- Outside temperature
- Holiday indicator
- Fleet event indicator

The P90 prediction is constrained to be at least as large as P50.

**Reason:** The rolling baseline provides a strong and interpretable typical-demand estimate. Quantile regression estimates a higher demand level while accounting for available upcoming conditions.

### Validation methodology

A chronological holdout was used, with training data before 1 May 2026 and validation data from 1 May 2026 onward.

This prevents future observations from being used to train the model for earlier validation predictions.

| Model | P50 pinball loss | P90 pinball loss | P90 coverage |
|---|---:|---:|---:|
| ML-only model | 8.4302 | 3.7838 | 91.97% |
| Hybrid model | 4.3762 | 3.7124 | 92.92% |

The hybrid model uses the Part 2 baseline for P50 and the quantile model for P90.

**Interpretation:** The hybrid approach improved P50 performance compared with the ML-only model on this holdout. P90 coverage was within the assessment's target range of 82–97%.

These are holdout results, not a guarantee of performance on unseen evaluation data.

## 4. Part 4: Battery Optimization

**Decision:** Use linear programming with SciPy's HiGHS solver to minimize the maximum forecast grid draw for each hub and day.

**Optimization approach:**
- Optimize each hub-day independently.
- Use P90 demand forecasts as the demand estimate.
- Choose hourly battery charging and discharging decisions.
- Minimize the daily maximum grid draw.

**Constraints:**
- Battery energy cannot be below zero.
- Battery energy cannot exceed its capacity.
- Charging and discharging cannot exceed maximum power.
- Grid draw cannot become negative.
- Battery energy starts and ends each day at zero.

Positive battery power means charging; negative battery power means discharging.

**Validation results:**
- Battery decisions generated: 2,688
- Hub-days optimized: 112
- Power constraint violations: 0
- Capacity constraint violations: 0
- Negative grid draw violations: 0
- Days not ending empty: 0

**Forecast-based peak reduction:**
- Average peak before battery: 162.03 kW
- Average peak after battery: 132.74 kW
- Average reduction: 29.29 kW
- Average percentage reduction: approximately 18.1%

These figures are based on the forecast used by the optimizer. They are not actual-demand evaluation results.

## 5. Production Design — 5,000 Hubs

For a production system with 5,000 hubs and 15-minute forecasts, the following architecture could be used:

```mermaid
flowchart TD
    A[Meter Data and Weather Feed] --> B[Data Ingestion]
    B --> C[Validation and Missing Data Handling]
    C --> D[Feature Store]
    D --> E[Demand Forecasting Service]
    E --> F[P50 and P90 Forecasts]
    F --> G[Battery Optimization Service]
    H[Battery State and Specifications] --> G
    G --> I[Safety and Constraint Validation]
    I --> J[Dispatch Commands]
    J --> K[Battery Management Systems]
    K --> L[Monitoring and Feedback]
    L --> D
    L --> M[Model and System Monitoring]
```

**Scaling considerations:**
- Process hubs independently where possible.
- Parallelize forecasting and hub-day optimization jobs.
- Use scheduled or event-driven processing for 15-minute intervals.
- Monitor data freshness, missing weather values and forecast quality.
- Store forecasts, battery states and dispatch decisions for auditing.
- Use a queue to handle large volumes of incoming meter data.

If the weather feed fails, the system should use a documented fallback such as the latest valid observation or a historical seasonal estimate, while flagging reduced forecast confidence.

### Production question 1: How was the forecast validated without looking into the future?

A chronological holdout was used. The model was trained on observations before 1 May 2026 and evaluated on later observations. Historical baseline calculations also use only readings before the target forecast date.

This avoids random splitting that could allow future patterns to leak into training.

### Production question 2: Which hub type or hour has the worst forecast, and why?

This requires a separate breakdown of holdout errors by hub type and hour. The overall validation results alone do not establish which segment performs worst.

**Before submission:** Calculate P50 and P90 pinball loss for each hub type and hour using the chronological holdout, then add the measured worst-performing segment and a plausible explanation supported by the data.

### Production question 3: How does the battery plan protect against a wrong forecast creating a new peak?

The current optimizer uses P90 rather than only the typical P50 forecast, giving it a more conservative demand estimate.

It also enforces battery power, energy capacity and non-negative forecast grid draw constraints.

However, forecast uncertainty can still cause an actual peak that differs from the optimized forecast peak. A production system should add a safety reserve, monitor actual demand against forecasts and re-optimize when updated information becomes available. These additional safeguards are production recommendations, not all implemented in the current assessment code.

### Production question 4: How does Part 4 search for a plan, and how does runtime grow?

Part 4 formulates battery dispatch as a linear programming problem and solves it using SciPy's HiGHS solver.

For each hub-day, the optimizer considers hourly battery movements and stored energy, subject to the operational constraints.

Hub-days are independent, so they can be processed in parallel.

For a finer time resolution, the number of decision variables and constraints increases approximately linearly with the number of time intervals. The number of hubs also increases the number of independent optimization problems. Actual solver runtime can grow faster than linearly with problem size, depending on the solver and constraint structure.

## 6. Current Limitations and Future Improvements

- The P50 forecast currently uses a rolling baseline rather than a learned median regression model.
- Worst-performing hub-type and hour analysis still needs to be measured on the holdout.
- The current battery optimization uses forecast demand; actual-demand uncertainty can still affect realized peaks.
- Production deployment should include battery state updates, weather fallback, safety reserves and operational monitoring.
- Performance should be tested on larger datasets and finer time intervals.
### Worst-performing hub type and hour

A segment-wise evaluation was performed using the chronological validation period.

**P50 forecast findings:**
- Worst-performing hub type: Mall, with a mean pinball loss of 5.0655 across 1,421 rows.
- Worst-performing hour: 14:00, with a mean pinball loss of 8.3954 across 239 rows.

**P90 forecast findings:**
- Worst-performing hub type: College, with a mean pinball loss of 4.3639.
- Worst-performing hour: 16:00, with a mean pinball loss of 6.3276.

The higher P50 error for malls may indicate more variable demand patterns that are not fully captured by the historical baseline. The higher afternoon errors may be associated with changing charging demand during busier hours. These are possible explanations and would require further analysis of actual demand patterns to confirm.