"""Generate the required PDF assessment report embedding candidate_december.png and diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
SCORER_DIR = ROOT / "scorer_results"
OUT_PDF = ROOT / "Spotter_Freight_Rate_ML_Report.pdf"

TEAL = colors.HexColor("#064A56")
DARK = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")


def build_report() -> None:
    metrics = json.loads((ARTIFACTS / "cv_results.json").read_text())
    cv = metrics["cv_summary"]
    sp = metrics["spatial_stress_test"]
    val_s = metrics["validation_summary"]
    dec_s = metrics["december_summary"]

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.48 * inch,
        title="Spotter ML Engineer Assessment - Freight Rate Prediction Report",
        author="Kushal Kabra",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontSize=16.5, leading=20, textColor=TEAL, spaceAfter=3
    )
    subtitle = ParagraphStyle(
        "Sub", parent=styles["Normal"], fontSize=9.3, leading=12, textColor=MUTED, spaceAfter=8
    )
    h2 = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontSize=11.5, leading=14.5, textColor=TEAL, spaceBefore=7, spaceAfter=3.5
    )
    body = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=8.8, leading=12.0, textColor=DARK, spaceAfter=4
    )
    bullet = ParagraphStyle(
        "Bullet", parent=body, leftIndent=12, bulletIndent=4, spaceAfter=2.5
    )
    caption = ParagraphStyle(
        "Caption", parent=styles["Normal"], fontSize=8.3, leading=11, textColor=MUTED, spaceBefore=2, spaceAfter=5
    )

    story = []

    # Header
    story.append(Paragraph("Freight Rate Prediction: Validation, Modeling & December Forecast", h1))
    story.append(
        Paragraph(
            "Spotter Machine Learning Engineer Assessment  |  Candidate: Kushal Kabra  |  Dataset: 48,000 train loads (Jan-Oct 2025), 12,000 validation loads (Nov-Dec 2025)",
            subtitle,
        )
    )

    # 1. Executive Summary
    story.append(Paragraph("1. Executive Summary", h2))
    ens = cv["Hybrid Ensemble (Final)"]["avg_clean"]
    f3_ens = cv["Hybrid Ensemble (Final)"]["folds_clean"][2]
    naive_lgb = cv["Naive LightGBM (Raw + quote_signal)"]["avg_clean"]
    story.append(
        Paragraph(
            f"Exploratory analysis of <b>data/train_test.csv</b> revealed five structural and data-quality challenges that break standard random-split GBDT pipelines: "
            f"(1) a sign-flipping spurious feature (<b>quote_signal</b>), (2) <b>{metrics['full_train_outliers_removed']}</b> corrupted target outliers (1.41%), "
            f"(3) sign-flipped negative load weights (292 train / 145 validation rows), (4) <b>8 unseen cities</b> accounting for 12.06% of validation loads, and "
            f"(5) a non-stationary temporal regime combining a +6.9%/year linear trend, a +4% quarter-end ramp (Mar, Jun, Sep, Dec), and a weekly market cycle. "
            f"Using a <b>two-stage Hybrid Parametric + GBDT Residual Ensemble</b> (Ridge trend stage + CatBoost/XGBoost/LightGBM nonlinear residual stage) "
            f"with purely coordinate-based spatial features, 3-fold expanding-window temporal CV RMSE drops from <b>${naive_lgb['RMSE']:.2f}</b> (Naive LightGBM) to "
            f"<b>${ens['RMSE']:.2f}</b> (<b>{ens['MAPE']:.2f}% MAPE</b>, <b>R2 = {ens['R2']:.4f}</b>; Fold 3 Sep-Oct RMSE <b>${f3_ens['RMSE']:.2f}</b>).",
            body,
        )
    )

    # 2. Validation & Data Split Strategy
    story.append(Paragraph("2. Validation & Data Split Strategy", h2))
    story.append(
        Paragraph(
            "Because <b>validation.csv</b> covers two strictly future months (Nov-Dec 2025) and introduces 8 cities never seen in training "
            "(Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego), a random K-fold split causes severe leakage: "
            "tree models memorize month-specific <b>quote_signal</b> signs and city IDs, inflating local CV while failing on Nov-Dec. "
            "To mirror the true deployment task without leakage, we designed a two-part validation protocol:",
            body,
        )
    )
    story.append(
        Paragraph(
            "• <b>Expanding-Window Temporal CV (3 x 2-month future horizons):</b> Fold 1 trains on Jan-Apr and validates on May-Jun; "
            "Fold 2 trains on Jan-Jun and validates on Jul-Aug; Fold 3 trains on Jan-Aug and validates on Sep-Oct (exact 2-month horizon match to Nov-Dec). "
            "All outlier filtering, weight medians, Stage 1 parameters, and Stage 2 trees are fit strictly inside each training window.",
            bullet,
        )
    )
    story.append(
        Paragraph(
            f"• <b>8-Unseen-City Spatial Stress Test:</b> On Fold 3 (Jan-Aug -> Sep-Oct), we additionally removed 8 cities from training "
            f"({sp['n_unseen']:,} unseen-city validation loads). Pure coordinate geometry achieved <b>${sp['unseen_metrics']['RMSE']:.2f} RMSE ({sp['unseen_metrics']['MAPE']:.2f}% MAPE)</b> "
            f"on unseen cities vs <b>${sp['seen_metrics']['RMSE']:.2f} RMSE ({sp['seen_metrics']['MAPE']:.2f}% MAPE)</b> on seen cities, outperforming city target encodings.",
            bullet,
        )
    )

    # 3. Data Quality & Temporal Findings
    story.append(Paragraph("3. Key Data-Quality Issues & Remediation", h2))
    story.append(
        Paragraph(
            "• <b>Spurious quote_signal (Dropped):</b> Monthly correlation with rate-per-mile flips from +0.48 (Jan-Mar, Jun, Sep) to -0.47 (Apr-May, Jul, Oct) and collapses to -0.01 in Aug (mean 2.05, std 0.22). "
            "Validation Nov-Dec has the exact August noise distribution (mean 2.05, std 0.22), confirming it must be dropped.",
            bullet,
        )
    )
    story.append(
        Paragraph(
            "• <b>Corrupted Target Outliers (Filtered in Training Only):</b> Fitting a robust Huber regression on log(rate/mile) ~ log(distance) + equipment exposes a zero-count gap between clean loads (|log_resid| < 0.25) and 677 corrupted loads (|log_resid| > 0.50, 0.2x-4.6x normal). Filtering |log_resid| <= 0.35 removes 100% of corrupted labels without touching valid short-haul loads.",
            bullet,
        )
    )
    story.append(
        Paragraph(
            "• <b>Sign-Flipped Negative Weights & Missing Values:</b> Negative weights mirror positive weights with inverted correlation to rate-per-mile (corr = -0.115 raw vs +0.115 on |weight|), proving sign-flip corruption; taking abs(weight) recovers the true signal. Missing weights (0.62% train / 1.38% val) use training equipment medians, and missing market_index (0.78% train / 2.08% val) uses same-day observable mean market_index (within-day std 0.025).",
            bullet,
        )
    )

    story.append(Spacer(1, 4))
    story.append(Image(str(ARTIFACTS / "eda_data_quality.png"), width=7.0 * inch, height=1.95 * inch))
    story.append(Paragraph("Figure 1: Visual verification of the three major data-quality traps in train_test.csv.", caption))

    story.append(PageBreak())

    # 4. Model Architecture & Temporal CV Results
    story.append(Paragraph("4. Modeling Approach & Temporal CV Comparison", h2))
    story.append(
        Paragraph(
            "We predict in <b>log(rate / distance)</b> space and convert back via exp(pred) * distance, which stabilizes variance across 70 to 3,440 mile hauls and guarantees strictly positive predictions. "
            "Standard tree models cannot extrapolate the +6.9%/year linear time trend beyond October 31. Our two-stage hybrid architecture solves this cleanly: "
            "<b>Stage 1</b> fits a regularized linear Ridge model on extrapolable temporal drivers (linear time t_years, daily market_index, quadratic 31-day quarter-end ramp, day-of-week harmonics) plus baseline structural terms; "
            "<b>Stage 2</b> trains a weighted ensemble of CatBoost (0.55), XGBoost (0.25), and LightGBM (0.20) on Stage 1 residuals using strictly time-invariant physical and coordinate features (excluding t_years and daily market_index so trees never cap future trend extrapolation).",
            body,
        )
    )

    table_data = [["Model", "Avg RMSE", "Avg MAE", "Avg MAPE", "Avg R2", "F3 (Sep-Oct) RMSE"]]
    for name, stats in cv.items():
        c = stats["avg_clean"]
        f3 = stats["folds_clean"][2]
        table_data.append(
            [
                name,
                f"${c['RMSE']:.2f}",
                f"${c['MAE']:.2f}",
                f"{c['MAPE']:.2f}%",
                f"{c['R2']:.4f}",
                f"${f3['RMSE']:.2f}",
            ]
        )

    tbl = Table(table_data, colWidths=[2.65 * inch, 0.85 * inch, 0.82 * inch, 0.85 * inch, 0.78 * inch, 1.15 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.3),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, LIGHT_BG]),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#E0F2F1")),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(Spacer(1, 4))
    story.append(tbl)
    story.append(Paragraph("Table 1: 3-fold expanding-window temporal CV results on clean holdout loads (all 3 folds are 2-month future horizons).", caption))

    story.append(Image(str(ARTIFACTS / "model_comparison_cv.png"), width=6.9 * inch, height=2.20 * inch))
    story.append(Paragraph("Figure 2: Model RMSE/MAPE progression across 3 expanding temporal folds (left) and Fold 3 percentage error distribution (right).", caption))

    story.append(Image(str(ARTIFACTS / "temporal_decomposition.png"), width=6.9 * inch, height=2.75 * inch))
    story.append(Paragraph("Figure 3: Daily clean rate-per-mile vs. daily market_index showing recurring Q1/Q2/Q3-end ramps (shaded) and weekly market waves.", caption))

    story.append(PageBreak())

    # 5. Fixed December 2025 Prediction Chart (Required Deliverable)
    story.append(Paragraph("5. Fixed December 2025 Prediction Chart (via score.py)", h2))
    story.append(
        Paragraph(
            f"Using the official <b>score.py</b> validation script, we verified all <b>{val_s['n_rows']:,}</b> final validation predictions "
            f"(mean <b>${val_s['mean_rate']:,.2f}</b>, median <b>${val_s['median_rate']:,.2f}</b>, range <b>${val_s['min_rate']:.2f} - ${val_s['max_rate']:,.2f}</b>) "
            f"and all <b>31</b> daily December predictions for the fixed lane (Lexington -> Fort Wayne, 360 miles, Dry Van, 32,000 lb). "
            f"City coordinates are looked up from train_test.csv, and daily December market_index is taken from the same-day observable market_index mean in validation.csv.",
            body,
        )
    )

    story.append(Spacer(1, 6))
    story.append(Image(str(SCORER_DIR / "candidate_december.png"), width=7.0 * inch, height=3.05 * inch))
    story.append(Paragraph("Figure 4: Official fixed December 2025 prediction chart generated by Spotter's score.py (scorer_results/candidate_december.png).", caption))

    story.append(Paragraph("Interpretation of the December 2025 Forecast", h2))
    story.append(
        Paragraph(
            f"• <b>Q4 Quarter-End Ramp:</b> Predicted rates climb steadily from <b>${dec_s['dec_01_rate']:.2f}</b> on Dec 1 to <b>${dec_s['dec_31_rate']:.2f}</b> on Dec 31 "
            f"(+{((dec_s['dec_31_rate'] / dec_s['dec_01_rate']) - 1.0) * 100:.1f}%), consistent with the +4% end-of-quarter surge observed in March, June, and September plus the +6.9%/year underlying drift.",
            bullet,
        )
    )
    story.append(
        Paragraph(
            "• <b>Weekly Spot Market Cycle:</b> Superimposed on the upward ramp is the recurring 7-day freight cycle peaking mid-week (Wed/Thu) and dipping over the weekend (Sat/Sun), driven jointly by daily market_index and day-of-week harmonics.",
            bullet,
        )
    )
    story.append(
        Paragraph(
            "• <b>Reproducibility:</b> Running <code>python -m src.train_and_predict</code> reproduces all CV metrics, generates <code>validation_predictions.csv</code> and <code>data/december_chart_inputs.csv</code>, creates all diagnostic charts, and executes <code>score.py</code> end-to-end.",
            bullet,
        )
    )

    doc.build(story)
    print(f"Generated PDF report: {OUT_PDF}")


if __name__ == "__main__":
    build_report()
