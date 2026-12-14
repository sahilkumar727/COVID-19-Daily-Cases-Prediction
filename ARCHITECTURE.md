# Architecture — COVID-19 Daily Cases Prediction

## Workflow

```mermaid
flowchart TD
    A[OWID COVID-19 CSV] --> B[Load selected columns]
    B --> C[Select country]
    C --> D[Parse dates and new_cases]
    D --> E[Sort chronologically and clean]
    E --> F[Create lag features: 1, 2, 3, 7 days]
    F --> G[Chronological 80/20 split]
    G --> H[Decision Tree Regressor]
    H --> I[Predict held-out daily cases]
    I --> J[MAE and RMSE]
    I --> K[Actual vs Predicted chart]
    K --> L[outputs/actual_vs_predicted.png]
```

## Components
1. **Data source:** Our World in Data COVID-19 dataset.
2. **Country filter:** Selects the requested country using `country` or `location`.
3. **Cleaning:** Parses dates, coerces numeric values, sorts observations and removes invalid rows.
4. **Feature engineering:** Uses prior-day case counts as lag features; no future values are used as predictors.
5. **Validation:** Uses an ordered chronological split rather than random shuffling.
6. **Model and metrics:** DecisionTreeRegressor with MAE/RMSE reporting.
7. **Output:** Saves an actual-vs-predicted time-series chart.

## Limitations
The model is a small educational baseline. It does not account for epidemiological mechanisms, reporting revisions, testing, variants or interventions.
