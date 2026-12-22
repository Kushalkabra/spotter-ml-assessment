"""Single-command end-to-end training, validation, prediction, and chart pipeline.

Usage:
    python -m src.train_and_predict
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import TEMPORAL_FOLDS, run_temporal_cv, run_unseen_city_stress_test
from src.features import build_city_coord_lookup, detect_clean_target_mask
from src.model import HybridFreightModel

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
SCORER_DIR = ROOT / "scorer_results"


def save_eda_data_quality_chart(train_df: pd.DataFrame, out_path: Path) -> None:
    """Plot the three major data-quality traps: quote_signal sign-flip, target outliers, weight sign-flip."""
    df = train_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]
    df["month"] = df["date"].dt.month
    clean_mask = detect_clean_target_mask(df)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=180)
    teal = "#064A56"
    coral = "#C84B31"
    slate = "#5C7680"

    # Panel 1: Monthly correlation(quote_signal, rpm)
    corrs = df.groupby("month").apply(
        lambda g: g["quote_signal"].corr(g["rpm"]), include_groups=False
    )
    colors = [teal if v >= 0 else coral for v in corrs.values]
    axes[0].bar(corrs.index, corrs.values, color=colors, width=0.68)
    axes[0].axhline(0, color="#333333", linewidth=0.9)
    axes[0].set_title("Trap 1: Spurious quote_signal", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Month (2025)")
    axes[0].set_ylabel("Corr(quote_signal, rate/mile)")
    axes[0].set_xticks(range(1, 11))
    axes[0].set_ylim(-0.62, 0.62)
    axes[0].grid(axis="y", color="#E2E8EA", linewidth=0.7)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Panel 2: Rate-per-mile clean vs corrupted outliers
    axes[1].hist(df.loc[clean_mask, "rpm"], bins=45, color=teal, alpha=0.85, label="Clean (98.59%)")
    axes[1].hist(df.loc[~clean_mask, "rpm"], bins=45, color=coral, alpha=0.85, label="Outliers (1.41%)")
    axes[1].set_yscale("log")
    axes[1].set_title("Trap 2: Corrupted Target Outliers", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Posted Rate per Mile ($/mi)")
    axes[1].set_ylabel("Load Count (log scale)")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", color="#E2E8EA", linewidth=0.7)
    axes[1].spines[["top", "right"]].set_visible(False)

    # Panel 3: Negative weight sign-flip mirror
    w_pos = df["weight"][df["weight"] > 0] / 1000.0
    w_neg = df["weight"][df["weight"] < 0] / 1000.0
    axes[2].hist(w_pos, bins=30, density=True, color=teal, alpha=0.75, label="Positive weight")
    axes[2].hist(-w_neg, bins=18, density=True, color=coral, alpha=0.65, label="|Negative weight|")
    axes[2].set_title("Trap 3: Sign-Flipped Weights", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Absolute Load Weight (1,000 lb)")
    axes[2].set_ylabel("Density")
    axes[2].legend(frameon=False, fontsize=8.5)
    axes[2].grid(axis="y", color="#E2E8EA", linewidth=0.7)
    axes[2].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_temporal_decomposition_chart(
    train_df: pd.DataFrame, val_df: pd.DataFrame, out_path: Path
) -> None:
    """Visualize daily clean rate-per-mile alongside market_index and quarter-end ramps."""
    tr = train_df.copy()
    va = val_df.copy()
    tr["date"] = pd.to_datetime(tr["date"])
    va["date"] = pd.to_datetime(va["date"])
    clean_tr = tr.loc[detect_clean_target_mask(tr)].copy()
    clean_tr["rpm"] = clean_tr["posted_rate"] / clean_tr["distance"]

    daily_rpm = clean_tr.groupby("date")["rpm"].mean()
    daily_mi = (
        pd.concat([tr[["date", "market_index"]], va[["date", "market_index"]]])
        .groupby("date")["market_index"]
        .mean()
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 5.4), dpi=180, sharex=True)
    teal = "#064A56"
    amber = "#C87D1E"

    ax1.plot(daily_rpm.index, daily_rpm.values, color=teal, linewidth=1.6, label="Daily mean clean $/mi")
    for q_start, q_end, lbl in [
        ("2025-03-01", "2025-03-31", "Q1-end ramp"),
        ("2025-06-01", "2025-06-30", "Q2-end ramp"),
        ("2025-09-01", "2025-09-30", "Q3-end ramp"),
        ("2025-12-01", "2025-12-31", "Q4-end (Dec val)"),
    ]:
        ax1.axvspan(pd.Timestamp(q_start), pd.Timestamp(q_end), color="#F4D35E", alpha=0.22)
        ax2.axvspan(pd.Timestamp(q_start), pd.Timestamp(q_end), color="#F4D35E", alpha=0.22)
    ax1.axvline(pd.Timestamp("2025-11-01"), color="#B83B5E", linestyle="--", linewidth=1.2, label="Train / Validation split")
    ax1.set_title("Temporal Structure: Linear Trend, Quarter-End Ramps, and Market Index", loc="left", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Mean Clean $/mi")
    ax1.legend(frameon=False, loc="upper left", fontsize=9)
    ax1.grid(axis="y", color="#E2E8EA", linewidth=0.7)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.plot(daily_mi.index, daily_mi.values, color=amber, linewidth=1.5, label="Daily mean market_index (Train + Val)")
    ax2.axvline(pd.Timestamp("2025-11-01"), color="#B83B5E", linestyle="--", linewidth=1.2)
    ax2.set_ylabel("Market Index")
    ax2.set_xlabel("Date (2025)")
    ax2.legend(frameon=False, loc="upper left", fontsize=9)
    ax2.grid(axis="y", color="#E2E8EA", linewidth=0.7)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_model_comparison_chart(cv_out: dict, out_path: Path) -> None:
    """Plot expanding-window CV RMSE comparison and Fold 3 residual percentage error distribution."""
    summary = cv_out["summary"]
    diag = cv_out["fold3_diagnostics"]

    names = list(summary.keys())
    short_names = [
        "Naive Ridge\n(Raw)",
        "Naive LGBM\n(Raw + QS)",
        "Clean LGBM\n(No Trend)",
        "Stage 1\nRidge",
        "Hybrid\nLGBM",
        "Hybrid\nXGBoost",
        "Hybrid\nCatBoost",
        "Hybrid\nEnsemble",
    ]
    rmses = [summary[n]["avg_clean"]["RMSE"] for n in names]
    mapes = [summary[n]["avg_clean"]["MAPE"] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    bar_colors = ["#B0BEC5", "#B0BEC5", "#78909C", "#4F8A8B", "#2B7A78", "#2B7A78", "#176B87", "#064A56"]
    y_pos = np.arange(len(short_names))
    bars = ax1.barh(y_pos, rmses, color=bar_colors, height=0.65)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("3-Fold Expanding Temporal CV RMSE ($)")
    ax1.set_title("Model Progression (Clean Holdout RMSE & MAPE)", loc="left", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, max(rmses) * 1.24)
    ax1.grid(axis="x", color="#E2E8EA", linewidth=0.7)
    ax1.spines[["top", "right"]].set_visible(False)
    for bar, rmse, mape in zip(bars, rmses, mapes):
        ax1.text(
            rmse + 3.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"${rmse:.1f} ({mape:.2f}%)",
            va="center",
            fontsize=8.2,
            color="#222222",
        )

    pct_err = (diag["y_pred"] - diag["y_true"]) / diag["y_true"] * 100.0
    ax2.hist(pct_err, bins=50, color="#064A56", alpha=0.82, edgecolor="white", linewidth=0.3)
    ax2.axvline(0.0, color="#C84B31", linestyle="--", linewidth=1.2)
    ax2.set_title("Fold 3 (Sep-Oct) Final Model % Error", loc="left", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Prediction Error (%)")
    ax2.set_ylabel("Load Count")
    ax2.set_xlim(-8, 8)
    ax2.grid(axis="y", color="#E2E8EA", linewidth=0.7)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.text(
        0.97,
        0.92,
        f"Mean: {pct_err.mean():+.2f}%\nStd: {pct_err.std():.2f}%\nMedAE: ${np.median(np.abs(diag['y_pred'] - diag['y_true'])):.1f}",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4F7F8", "edgecolor": "#C7D3D6"},
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    SCORER_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train_test.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    val_template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    dec_template_path = DATA_DIR / "december_chart_inputs_template.csv"
    dec_inputs = pd.read_csv(
        dec_template_path if dec_template_path.exists() else (DATA_DIR / "december_chart_inputs.csv")
    )

    print("1/5 Running 3-fold expanding-window temporal CV...")
    cv_out = run_temporal_cv(train_df)
    for name, stats in cv_out["summary"].items():
        c = stats["avg_clean"]
        f3 = stats["folds_clean"][2]
        print(
            f"  {name:40s} | Avg RMSE=${c['RMSE']:6.2f}, MAE=${c['MAE']:5.2f}, "
            f"MAPE={c['MAPE']:.3f}%, R2={c['R2']:.4f} | F3 RMSE=${f3['RMSE']:6.2f}"
        )

    print("2/5 Running 8-unseen-city spatial stress test on Fold 3...")
    spatial_out = run_unseen_city_stress_test(train_df, n_holdout_cities=8)
    print(
        f"  Seen cities ({spatial_out['n_seen']:,} rows): "
        f"RMSE=${spatial_out['seen_metrics']['RMSE']:.2f}, MAPE={spatial_out['seen_metrics']['MAPE']:.3f}%"
    )
    print(
        f"  Unseen cities ({spatial_out['n_unseen']:,} rows): "
        f"RMSE=${spatial_out['unseen_metrics']['RMSE']:.2f}, MAPE={spatial_out['unseen_metrics']['MAPE']:.3f}%"
    )

    print("3/5 Training final Hybrid Ensemble on full Jan-Oct 2025 training data...")
    all_dates_mi = pd.concat(
        [
            train_df[["date", "market_index"]],
            val_df[["date", "market_index"]],
        ],
        ignore_index=True,
    )
    all_dates_mi["date"] = pd.to_datetime(all_dates_mi["date"])
    day_mi_map = all_dates_mi.groupby("date")["market_index"].mean()

    final_model = HybridFreightModel(random_state=42).fit(train_df, day_mi_map)
    print(f"  Removed {final_model.n_outliers_removed_} corrupted training target outliers.")

    # Predict 12,000 validation rows aligned to template load_id order
    val_preds = final_model.predict(val_df, day_mi_map)
    pred_lookup = dict(zip(val_df["load_id"].astype(str), np.round(val_preds, 2)))
    val_out = val_template[["load_id"]].copy()
    val_out["predicted_rate"] = val_out["load_id"].astype(str).map(pred_lookup)
    val_out_path = ROOT / "validation_predictions.csv"
    val_out.to_csv(val_out_path, index=False)
    print(
        f"  Saved {val_out_path.name}: n={len(val_out):,}, "
        f"mean=${val_out['predicted_rate'].mean():.2f}, "
        f"min=${val_out['predicted_rate'].min():.2f}, max=${val_out['predicted_rate'].max():.2f}"
    )

    # Predict 31 fixed December chart rows using exact city coordinates + daily market_index
    coord_lookup = build_city_coord_lookup(train_df)
    dec_feat_df = dec_inputs.copy()
    dec_feat_df["pickup_lat"] = dec_feat_df["pickup"].map(lambda c: coord_lookup[c][0])
    dec_feat_df["pickup_lon"] = dec_feat_df["pickup"].map(lambda c: coord_lookup[c][1])
    dec_feat_df["delivery_lat"] = dec_feat_df["delivery"].map(lambda c: coord_lookup[c][0])
    dec_feat_df["delivery_lon"] = dec_feat_df["delivery"].map(lambda c: coord_lookup[c][1])

    dec_preds = final_model.predict(dec_feat_df, day_mi_map)
    dec_out = dec_inputs[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    dec_out["predicted_rate"] = np.round(dec_preds, 2)
    dec_out_path = DATA_DIR / "december_chart_inputs.csv"
    dec_out.to_csv(dec_out_path, index=False)
    print(
        f"  Saved data/{dec_out_path.name}: Dec 1=${dec_out['predicted_rate'].iloc[0]:.2f}, "
        f"Dec 31=${dec_out['predicted_rate'].iloc[-1]:.2f}, "
        f"min=${dec_out['predicted_rate'].min():.2f}, max=${dec_out['predicted_rate'].max():.2f}"
    )

    print("4/5 Saving diagnostic charts and CV JSON...")
    save_eda_data_quality_chart(train_df, ARTIFACTS_DIR / "eda_data_quality.png")
    save_temporal_decomposition_chart(train_df, val_df, ARTIFACTS_DIR / "temporal_decomposition.png")
    save_model_comparison_chart(cv_out, ARTIFACTS_DIR / "model_comparison_cv.png")

    metrics_payload = {
        "temporal_folds": TEMPORAL_FOLDS,
        "cv_summary": cv_out["summary"],
        "spatial_stress_test": spatial_out,
        "full_train_outliers_removed": final_model.n_outliers_removed_,
        "validation_summary": {
            "n_rows": int(len(val_out)),
            "mean_rate": float(val_out["predicted_rate"].mean()),
            "median_rate": float(val_out["predicted_rate"].median()),
            "min_rate": float(val_out["predicted_rate"].min()),
            "max_rate": float(val_out["predicted_rate"].max()),
        },
        "december_summary": {
            "dec_01_rate": float(dec_out["predicted_rate"].iloc[0]),
            "dec_31_rate": float(dec_out["predicted_rate"].iloc[-1]),
            "min_rate": float(dec_out["predicted_rate"].min()),
            "max_rate": float(dec_out["predicted_rate"].max()),
            "mean_rate": float(dec_out["predicted_rate"].mean()),
        },
    }
    (ARTIFACTS_DIR / "cv_results.json").write_text(json.dumps(metrics_payload, indent=2))

    print("5/5 Running official Spotter score.py validation...")
    cmd = [
        sys.executable,
        str(ROOT / "score.py"),
        "--predictions",
        str(val_out_path),
        "--december-predictions",
        str(dec_out_path),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    print(proc.stdout.strip())


if __name__ == "__main__":
    main()
