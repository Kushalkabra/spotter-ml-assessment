"""Data cleaning and feature engineering for Spotter Freight Rate Prediction.

Key data-quality fixes discovered during EDA:
1. Drop `quote_signal`: its correlation with rate-per-mile flips sign across months
   (+0.48 in Jan-Mar/Jun/Sep, -0.47 in Apr-May/Jul/Oct, ~0 in Aug) and matches the
   zero-correlation noise regime in Nov-Dec.
2. Fix sign-flipped negative weights via `abs(weight)` (292 train, 145 val rows).
3. Impute missing `weight` using training-fold equipment medians.
4. Impute missing `market_index` using same-day observable mean `market_index`
   (within-day std is ~0.025 vs between-day std ~0.15).
5. Filter corrupted training target outliers (~1.41% of train rows) using a robust
   Huber regression on log(rate/mile) ~ log(distance) + equipment fitted strictly
   inside each training split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

ORIGIN_DATE = pd.Timestamp("2025-01-01")
OUTLIER_LOG_RESID_THRESHOLD = 0.35

STAGE1_FEATURES = [
    "t_years",
    "mi_day",
    "mi_diff",
    "q_ramp",
    "q_ramp2",
    "sin_dow",
    "cos_dow",
    "log_dist",
    "inv_dist",
    "weight_klb",
    "eq_reefer",
    "eq_flatbed",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]

# Stage 2 tree models intentionally exclude t_years and mi_day so 100% of macro
# temporal extrapolation is handled smoothly by Stage 1 Ridge.
STAGE2_FEATURES = [
    "distance",
    "log_dist",
    "inv_dist",
    "sqrt_dist",
    "weight",
    "weight_klb",
    "weight_missing",
    "eq_reefer",
    "eq_flatbed",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "mid_lat",
    "mid_lon",
    "dlat",
    "dlon",
    "abs_dlat",
    "abs_dlon",
    "haversine_miles",
    "circuity",
    "sin_bearing",
    "cos_bearing",
    "mi_diff",
    "days_to_q_end",
    "q_ramp",
    "q_ramp2",
    "dow",
    "sin_dow",
    "cos_dow",
    "dom",
    "dist_x_weight",
]


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Great-circle distance in statute miles."""
    earth_radius_miles = 3958.7613
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def detect_clean_target_mask(
    df: pd.DataFrame, threshold: float = OUTLIER_LOG_RESID_THRESHOLD
) -> np.ndarray:
    """Identify clean training rows by fitting a robust Huber baseline on log(rpm).

    EDA shows a zero-count gap between clean rows (|log_resid| < 0.25) and corrupted
    target rows (|log_resid| > 0.50), making threshold=0.35 cleanly separate both.
    """
    x_robust = np.column_stack(
        [
            np.log(df["distance"].astype(float).values),
            (df["equipment"] == "Reefer").astype(float).values,
            (df["equipment"] == "Flatbed").astype(float).values,
        ]
    )
    y_log_rpm = np.log((df["posted_rate"] / df["distance"]).astype(float).values)
    huber = HuberRegressor().fit(x_robust, y_log_rpm)
    log_resid = y_log_rpm - huber.predict(x_robust)
    return np.abs(log_resid) <= threshold


def compute_equipment_weight_medians(train_df: pd.DataFrame) -> dict[str, float]:
    """Compute positive weight medians per equipment type on the training split."""
    return (
        train_df.groupby("equipment")["weight"]
        .apply(lambda s: float(s.abs().median()))
        .to_dict()
    )


def build_city_coord_lookup(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Build exact city -> (lat, lon) lookup from labeled/observable load data."""
    pickup = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    delivery = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    combined = pd.concat([pickup, delivery], ignore_index=True).drop_duplicates("city")
    return {
        str(row.city): (float(row.lat), float(row.lon))
        for row in combined.itertuples(index=False)
    }


def build_features(
    df: pd.DataFrame,
    day_mi_map: pd.Series,
    weight_medians: dict[str, float],
) -> pd.DataFrame:
    """Create leakage-free, spatially and temporally extrapolable feature matrix."""
    out = pd.DataFrame(index=df.index)
    dates = pd.to_datetime(df["date"])

    # Clean weight: fix sign flips with abs() and impute missing via training equipment median
    w_raw = pd.to_numeric(df["weight"], errors="coerce")
    fallback_w = float(np.median(list(weight_medians.values())))
    eq_med = df["equipment"].map(weight_medians).fillna(fallback_w)
    w_clean = w_raw.abs().fillna(eq_med)

    # Clean market_index: use same-day mean market_index for missing or fixed-chart rows
    mi_day = dates.map(day_mi_map).astype(float)
    if mi_day.isna().any():
        mi_day = mi_day.fillna(float(day_mi_map.mean()))
    if "market_index" in df.columns:
        mi_raw = pd.to_numeric(df["market_index"], errors="coerce")
        mi_clean = mi_raw.fillna(mi_day)
    else:
        mi_clean = mi_day
    mi_diff = mi_clean - mi_day

    # Distance & spatial geometry (generalizes smoothly to unseen cities)
    dist = df["distance"].astype(float)
    plat = df["pickup_lat"].astype(float)
    plon = df["pickup_lon"].astype(float)
    dlat_coord = df["delivery_lat"].astype(float)
    dlon_coord = df["delivery_lon"].astype(float)

    hav = haversine_miles(plat, plon, dlat_coord, dlon_coord)
    dlat = dlat_coord - plat
    dlon = dlon_coord - plon
    bearing = np.arctan2(dlon, dlat)

    # Temporal features: linear trend, quarter-end ramp, and weekly cycle
    t_days = (dates - ORIGIN_DATE).dt.days.astype(float)
    dow = dates.dt.dayofweek.astype(float)
    q_end = dates.dt.to_period("Q").dt.end_time
    days_to_q_end = (q_end - dates).dt.days.astype(float)
    q_ramp = np.clip(31.0 - days_to_q_end, 0.0, 31.0) / 31.0

    out["distance"] = dist
    out["log_dist"] = np.log(dist)
    out["inv_dist"] = 100.0 / dist
    out["sqrt_dist"] = np.sqrt(dist)

    out["weight"] = w_clean
    out["weight_klb"] = w_clean / 1000.0
    out["weight_missing"] = w_raw.isna().astype(float)

    out["eq_reefer"] = (df["equipment"] == "Reefer").astype(float)
    out["eq_flatbed"] = (df["equipment"] == "Flatbed").astype(float)

    out["pickup_lat"] = plat
    out["pickup_lon"] = plon
    out["delivery_lat"] = dlat_coord
    out["delivery_lon"] = dlon_coord
    out["mid_lat"] = 0.5 * (plat + dlat_coord)
    out["mid_lon"] = 0.5 * (plon + dlon_coord)
    out["dlat"] = dlat
    out["dlon"] = dlon
    out["abs_dlat"] = np.abs(dlat)
    out["abs_dlon"] = np.abs(dlon)
    out["haversine_miles"] = hav
    out["circuity"] = np.clip(dist / np.maximum(hav, 1.0), 1.0, 5.0)
    out["sin_bearing"] = np.sin(bearing)
    out["cos_bearing"] = np.cos(bearing)

    out["mi_day"] = mi_day
    out["mi_diff"] = mi_diff
    out["t_years"] = t_days / 365.0
    out["days_to_q_end"] = days_to_q_end
    out["q_ramp"] = q_ramp
    out["q_ramp2"] = q_ramp ** 2
    out["dow"] = dow
    out["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["dom"] = dates.dt.day.astype(float)
    out["dist_x_weight"] = out["log_dist"] * out["weight_klb"]

    return out
