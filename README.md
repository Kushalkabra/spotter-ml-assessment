# Spotter Freight Rate Prediction — ML Assessment Solution

A clean, leakage-free, reproducible solution for the Spotter Machine Learning Engineer coding assessment.

## Quick Start (Single Command)

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt

# 1. Run expanding-window temporal CV, unseen-city spatial stress test,
#    train the final model, generate predictions, and run score.py:
python -m src.train_and_predict

# 2. (Optional) Regenerate the PDF report:
python -m src.generate_report

# 3. Verify directly with Spotter's official scorer:
python score.py \
  --predictions validation_predictions.csv \
  --december-predictions data/december_chart_inputs.csv
```

## Key EDA Findings & Data-Quality Fixes

1. **Spurious `quote_signal` feature (dropped):** Its monthly correlation with rate-per-mile flips sign across months (`+0.48` in Jan–Mar, Jun, Sep; `-0.47` in Apr–May, Jul, Oct; `-0.01` in Aug) and matches the zero-correlation August noise regime in Nov–Dec (`mean ≈ 2.05, std ≈ 0.22`). A random split leaks this feature and severely degrades Nov–Dec generalization.
2. **Corrupted target outliers (`677` rows / `1.41%`):** Fitting a robust Huber regression on `log(rate / distance) ~ log(distance) + equipment` inside each training fold reveals a zero-count gap between clean loads (`|log_resid| < 0.25`) and corrupted targets (`|log_resid| > 0.50`, `0.2x–4.6x` normal). Filtering `|log_resid| <= 0.35` removes corrupted labels without affecting valid short-haul loads.
3. **Sign-flipped negative weights (`292` train / `145` val rows):** Negative weights mirror positive weights with inverted rate correlation (`-0.115` raw vs `+0.115` on `|weight|`). Applying `abs(weight)` restores the true physical weight; missing weights (`0.62%` train / `1.38%` val) are imputed with training-fold equipment medians.
4. **Missing `market_index` (`0.78%` train / `2.08%` val):** Within-day standard deviation is only `0.025` vs `0.15` between days, so missing values are imputed using the same-day observable mean `market_index`.
5. **8 unseen cities in `validation.csv` (`12.06%` of loads):** City rate effects vary smoothly in `(lat, lon)` (`LOCO kNN R² ≈ 0.92`). Using pure coordinate geometry (lat/lon, midpoint, deltas, haversine, road circuity, bearing) outperforms city target encodings on both seen and unseen cities.
6. **Non-stationary temporal dynamics:** Daily `log(rate/mile)` is governed by `market_index`, a `+6.9%/year` linear trend, a `+4%` quarter-end ramp across the final 31 days of each quarter (Mar, Jun, Sep, and therefore Dec), and a weekly cycle (`R² = 0.985` on daily averages).

## Validation Strategy & Results

We use **3-fold expanding-window temporal CV** (2-month future horizons matching Nov–Dec: `Jan–Apr -> May–Jun`, `Jan–Jun -> Jul–Aug`, `Jan–Aug -> Sep–Oct`) plus an **8-unseen-city spatial stress test** on Fold 3.

| Model | 3-Fold Avg RMSE | 3-Fold Avg MAE | 3-Fold Avg MAPE | Avg R² | Fold 3 (Sep–Oct) RMSE |
|---|---:|---:|---:|---:|---:|
| Naive Ridge (Raw + `quote_signal`) | $142.31 | $105.05 | 6.96% | 0.9891 | $123.01 |
| Naive LightGBM (Raw + `quote_signal`) | $200.40 | $126.45 | 6.02% | 0.9778 | $149.38 |
| Clean LightGBM (No Trend Extrapolation) | $92.93 | $68.68 | 2.87% | 0.9952 | $120.98 |
| Stage 1 Parametric Ridge | $68.77 | $47.51 | 2.05% | 0.9975 | $68.99 |
| Hybrid LightGBM | $52.12 | $35.82 | 1.49% | 0.9986 | $50.26 |
| Hybrid XGBoost | $51.55 | $35.47 | 1.48% | 0.9986 | $49.61 |
| Hybrid CatBoost | $50.73 | $34.90 | 1.45% | 0.9986 | $48.66 |
| **Hybrid Ensemble (Final)** | **$50.99** | **$35.09** | **1.46%** | **0.9986** | **$49.01** |

- **8-Unseen-City Spatial Stress Test (Fold 3):** Seen cities `$48.59 RMSE (1.51% MAPE)` vs. Unseen cities `$55.04 RMSE (1.58% MAPE)`.

## Repository Structure

```
├── README.md                          # Project overview and run instructions
├── requirements.txt                   # Python dependencies
├── score.py                           # Official Spotter validation & chart script
├── validation_predictions.csv         # 12,000 final validation predictions
├── Spotter_Freight_Rate_ML_Report.pdf # Submission PDF report with candidate_december.png
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv      # 31 completed December predictions
├── src/
│   ├── features.py                    # Cleaning + spatial/temporal feature engineering
│   ├── model.py                       # Two-stage Hybrid Parametric + GBDT Ensemble
│   ├── evaluate.py                    # Expanding temporal CV + unseen-city stress test
│   ├── train_and_predict.py           # End-to-end training, prediction & scorer runner
│   └── generate_report.py             # Generates Spotter_Freight_Rate_ML_Report.pdf
├── scorer_results/
│   └── candidate_december.png         # Official December chart from score.py
└── artifacts/
    ├── cv_results.json
    ├── eda_data_quality.png
    ├── temporal_decomposition.png
    └── model_comparison_cv.png
```
