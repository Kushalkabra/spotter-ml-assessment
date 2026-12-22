"""Leakage-free expanding-window temporal CV and unseen-city spatial stress test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    STAGE2_FEATURES,
    build_features,
    compute_equipment_weight_medians,
    detect_clean_target_mask,
)
from src.model import HybridFreightModel

TEMPORAL_FOLDS = [
    ("Fold 1 (Jan-Apr -> May-Jun)", "2025-05-01", "2025-07-01"),
    ("Fold 2 (Jan-Jun -> Jul-Aug)", "2025-07-01", "2025-09-01"),
    ("Fold 3 (Jan-Aug -> Sep-Oct)", "2025-09-01", "2025-11-01"),
]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    medae = float(np.median(np.abs(err)))
    mape = float(np.mean(np.abs(err / y_true)) * 100.0)
    r2 = float(1.0 - np.sum(err ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
    return {"RMSE": rmse, "MAE": mae, "MedAE": medae, "MAPE": mape, "R2": r2}


def _naive_features(df: pd.DataFrame, tr_ref: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(df["date"])
    return pd.DataFrame(
        {
            "distance": df["distance"],
            "weight": df["weight"].fillna(tr_ref["weight"].median()),
            "market_index": df["market_index"].fillna(tr_ref["market_index"].median()),
            "quote_signal": df["quote_signal"],
            "eq_reefer": (df["equipment"] == "Reefer").astype(float),
            "eq_flatbed": (df["equipment"] == "Flatbed").astype(float),
            "pickup_lat": df["pickup_lat"],
            "pickup_lon": df["pickup_lon"],
            "delivery_lat": df["delivery_lat"],
            "delivery_lon": df["delivery_lon"],
            "dow": dates.dt.dayofweek,
            "month": dates.dt.month,
        }
    )


def run_temporal_cv(train_df: pd.DataFrame) -> dict:
    """Evaluate baselines and hybrid models across 3 expanding 2-month future folds."""
    df = train_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    full_clean_mask = pd.Series(detect_clean_target_mask(df), index=df.index)

    model_names = [
        "Naive Ridge (Raw + quote_signal)",
        "Naive LightGBM (Raw + quote_signal)",
        "Clean LightGBM (No Trend Extrapolation)",
        "Stage 1 Parametric Ridge",
        "Hybrid LightGBM",
        "Hybrid XGBoost",
        "Hybrid CatBoost",
        "Hybrid Ensemble (Final)",
    ]
    fold_clean: dict[str, list[dict[str, float]]] = {m: [] for m in model_names}
    fold_raw: dict[str, list[dict[str, float]]] = {m: [] for m in model_names}
    fold3_diagnostics: dict[str, np.ndarray] = {}

    for fname, split_start, split_end in TEMPORAL_FOLDS:
        tr_raw = df[df["date"] < split_start].copy()
        va_raw = df[(df["date"] >= split_start) & (df["date"] < split_end)].copy()
        va_clean_bool = full_clean_mask.loc[va_raw.index].values
        y_va_raw = va_raw["posted_rate"].values
        y_va_clean = y_va_raw[va_clean_bool]

        day_mi_map = (
            pd.concat([tr_raw[["date", "market_index"]], va_raw[["date", "market_index"]]])
            .groupby("date")["market_index"]
            .mean()
        )

        # 1. Naive Ridge (raw, with quote_signal)
        m_ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        m_ridge.fit(_naive_features(tr_raw, tr_raw), tr_raw["posted_rate"])
        p_ridge = np.clip(m_ridge.predict(_naive_features(va_raw, tr_raw)), 10.0, None)

        # 2. Naive LightGBM (raw, with quote_signal)
        m_nlgb = lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1
        )
        m_nlgb.fit(_naive_features(tr_raw, tr_raw), tr_raw["posted_rate"])
        p_nlgb = np.clip(m_nlgb.predict(_naive_features(va_raw, tr_raw)), 10.0, None)

        # 3. Clean LightGBM (cleaned, engineered features, no Stage 1 trend detrending)
        tr_clean = tr_raw.loc[detect_clean_target_mask(tr_raw)].copy()
        w_med = compute_equipment_weight_medians(tr_clean)
        x_tr_c = build_features(tr_clean, day_mi_map, w_med)
        x_va_c = build_features(va_raw, day_mi_map, w_med)
        no_trend_cols = STAGE2_FEATURES + ["mi_day"]
        m_clgb = lgb.LGBMRegressor(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        m_clgb.fit(x_tr_c[no_trend_cols], np.log(tr_clean["posted_rate"] / tr_clean["distance"]))
        p_clgb = np.exp(m_clgb.predict(x_va_c[no_trend_cols])) * va_raw["distance"].values

        # 4-8. Hybrid Parametric + GBDT Ensemble
        hybrid = HybridFreightModel(random_state=42).fit(tr_raw, day_mi_map)
        comps = hybrid.predict_components(va_raw, day_mi_map)

        preds_map = {
            "Naive Ridge (Raw + quote_signal)": p_ridge,
            "Naive LightGBM (Raw + quote_signal)": p_nlgb,
            "Clean LightGBM (No Trend Extrapolation)": p_clgb,
            "Stage 1 Parametric Ridge": comps["stage1"],
            "Hybrid LightGBM": comps["lightgbm"],
            "Hybrid XGBoost": comps["xgboost"],
            "Hybrid CatBoost": comps["catboost"],
            "Hybrid Ensemble (Final)": comps["ensemble"],
        }
        for name, pred in preds_map.items():
            fold_clean[name].append(compute_metrics(y_va_clean, pred[va_clean_bool]))
            fold_raw[name].append(compute_metrics(y_va_raw, pred))

        if split_start == "2025-09-01":
            fold3_diagnostics = {
                "y_true": y_va_clean,
                "y_pred": comps["ensemble"][va_clean_bool],
                "distance": va_raw["distance"].values[va_clean_bool],
                "date": va_raw["date"].values[va_clean_bool],
            }

    summary = {}
    for name in model_names:
        avg_c = {
            k: float(np.mean([f[k] for f in fold_clean[name]]))
            for k in ["RMSE", "MAE", "MedAE", "MAPE", "R2"]
        }
        avg_r = {
            k: float(np.mean([f[k] for f in fold_raw[name]]))
            for k in ["RMSE", "MAE", "MedAE", "MAPE", "R2"]
        }
        summary[name] = {
            "avg_clean": avg_c,
            "avg_raw": avg_r,
            "folds_clean": fold_clean[name],
            "folds_raw": fold_raw[name],
        }
    return {"summary": summary, "fold3_diagnostics": fold3_diagnostics}


def run_unseen_city_stress_test(train_df: pd.DataFrame, n_holdout_cities: int = 8) -> dict:
    """Hold out 8 cities on Fold 3 (Sep-Oct) to mirror validation.csv's 8 unseen cities."""
    df = train_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    full_clean_mask = pd.Series(detect_clean_target_mask(df), index=df.index)

    tr_raw = df[df["date"] < "2025-09-01"].copy()
    va_raw = df[df["date"] >= "2025-09-01"].copy()
    va_clean = va_raw.loc[full_clean_mask.loc[va_raw.index]].copy()

    rng = np.random.default_rng(42)
    held_out = sorted(rng.choice(sorted(tr_raw["pickup"].unique()), size=n_holdout_cities, replace=False))
    held_set = set(held_out)

    tr_spatial = tr_raw[~tr_raw["pickup"].isin(held_set) & ~tr_raw["delivery"].isin(held_set)].copy()
    day_mi_map = (
        pd.concat([tr_raw[["date", "market_index"]], va_raw[["date", "market_index"]]])
        .groupby("date")["market_index"]
        .mean()
    )

    model = HybridFreightModel(random_state=42).fit(tr_spatial, day_mi_map)
    pred = model.predict(va_clean, day_mi_map)
    y_true = va_clean["posted_rate"].values
    is_unseen = (va_clean["pickup"].isin(held_set) | va_clean["delivery"].isin(held_set)).values

    return {
        "held_out_cities": held_out,
        "n_seen": int((~is_unseen).sum()),
        "n_unseen": int(is_unseen.sum()),
        "seen_metrics": compute_metrics(y_true[~is_unseen], pred[~is_unseen]),
        "unseen_metrics": compute_metrics(y_true[is_unseen], pred[is_unseen]),
        "all_metrics": compute_metrics(y_true, pred),
    }
