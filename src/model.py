"""Hybrid Parametric + GBDT Residual Ensemble for Freight Rate Prediction.

Architecture:
- Target space: log(posted_rate / distance), i.e., log rate-per-mile.
- Stage 1 (Extrapolable Parametric Model): StandardScaler + Ridge regression capturing
  the linear inflation/time trend, daily market_index, quarter-end ramp, day-of-week
  harmonics, and baseline structural effects.
- Stage 2 (Nonlinear Residual Ensemble): Weighted blend of CatBoost, XGBoost, and
  LightGBM trained on Stage 1 residuals using strictly time-invariant physical and
  spatial features (excluding t_years and mi_day) so tree models cannot cap or distort
  future trend extrapolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    STAGE1_FEATURES,
    STAGE2_FEATURES,
    build_features,
    compute_equipment_weight_medians,
    detect_clean_target_mask,
)


@dataclass
class HybridFreightModel:
    """Two-stage parametric-trend + GBDT-residual freight rate model."""

    weights: tuple[float, float, float] = (0.55, 0.25, 0.20)  # (CatBoost, XGBoost, LightGBM)
    random_state: int = 42
    stage1_model: Pipeline | None = field(default=None, init=False)
    catboost_model: CatBoostRegressor | None = field(default=None, init=False)
    xgboost_model: xgb.XGBRegressor | None = field(default=None, init=False)
    lightgbm_model: lgb.LGBMRegressor | None = field(default=None, init=False)
    weight_medians_: dict[str, float] = field(default_factory=dict, init=False)
    n_outliers_removed_: int = field(default=0, init=False)

    def fit(self, train_df: pd.DataFrame, day_mi_map: pd.Series) -> "HybridFreightModel":
        clean_mask = detect_clean_target_mask(train_df)
        self.n_outliers_removed_ = int((~clean_mask).sum())
        clean_df = train_df.loc[clean_mask].copy()
        y_log_rpm = np.log((clean_df["posted_rate"] / clean_df["distance"]).astype(float).values)

        self.weight_medians_ = compute_equipment_weight_medians(clean_df)
        x_tr = build_features(clean_df, day_mi_map, self.weight_medians_)

        # Stage 1: extrapolable parametric model
        self.stage1_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        self.stage1_model.fit(x_tr[STAGE1_FEATURES], y_log_rpm)
        stage1_pred = self.stage1_model.predict(x_tr[STAGE1_FEATURES])
        residuals = y_log_rpm - stage1_pred

        # Stage 2: diverse GBDT ensemble on time-invariant residuals
        x_s2 = x_tr[STAGE2_FEATURES]
        self.catboost_model = CatBoostRegressor(
            iterations=1800,
            learning_rate=0.035,
            depth=7,
            l2_leaf_reg=5.0,
            random_seed=self.random_state,
            verbose=0,
        )
        self.catboost_model.fit(x_s2, residuals)

        self.xgboost_model = xgb.XGBRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=self.random_state,
            n_jobs=4,
            verbosity=0,
        )
        self.xgboost_model.fit(x_s2, residuals)

        self.lightgbm_model = lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=self.random_state,
            verbose=-1,
        )
        self.lightgbm_model.fit(x_s2, residuals)
        return self

    def predict_components(
        self, df: pd.DataFrame, day_mi_map: pd.Series
    ) -> dict[str, np.ndarray]:
        assert self.stage1_model is not None
        assert self.catboost_model is not None
        assert self.xgboost_model is not None
        assert self.lightgbm_model is not None

        x = build_features(df, day_mi_map, self.weight_medians_)
        dist = df["distance"].astype(float).values
        s1 = self.stage1_model.predict(x[STAGE1_FEATURES])
        x_s2 = x[STAGE2_FEATURES]

        cb_log = s1 + self.catboost_model.predict(x_s2)
        xgb_log = s1 + self.xgboost_model.predict(x_s2)
        lgb_log = s1 + self.lightgbm_model.predict(x_s2)
        w_cb, w_xgb, w_lgb = self.weights
        ens_log = w_cb * cb_log + w_xgb * xgb_log + w_lgb * lgb_log

        return {
            "stage1": np.exp(s1) * dist,
            "catboost": np.exp(cb_log) * dist,
            "xgboost": np.exp(xgb_log) * dist,
            "lightgbm": np.exp(lgb_log) * dist,
            "ensemble": np.exp(ens_log) * dist,
            "ensemble_log_rpm": ens_log,
        }

    def predict(self, df: pd.DataFrame, day_mi_map: pd.Series) -> np.ndarray:
        return self.predict_components(df, day_mi_map)["ensemble"]
