"""Phase 4: Comprehensive Exploratory Data Analysis (EDA).

Generates all 13 publication-grade static visualizations with consistent visual styling,
handles skewed turnaround times with log1p transformation, saves aggregated EDA tables
for the Streamlit dashboard, and records exact statistical observations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import ensure_directories, get_logger, load_config, resolve_path

logger = get_logger(__name__)

PALETTE_PRIMARY = "#1B4965"
PALETTE_ACCENT = "#CA6702"
PALETTE_TEAL = "#2A9D8F"
PALETTE_RED = "#AE2012"
PALETTE_SLATE = "#6C757D"


def _set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_eda(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute Phase 4 EDA across cleaned request-level and entity-level datasets."""
    cfg = cfg or load_config()
    ensure_directories(cfg)
    _set_style()

    cleaned_path = resolve_path(cfg["paths"]["cleaned_data"])
    entity_path = resolve_path(cfg["paths"]["entity_features"])
    charts_dir = resolve_path(cfg["paths"]["charts_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    logger.info("Loading cleaned request data and entity features for EDA...")
    df = pd.read_parquet(cleaned_path)
    entity_df = pd.read_parquet(entity_path)

    for col in ["service_type", "department", "office_code", "district", "service_status", "application_channel", "service_priority"]:
        if str(df[col].dtype) == "category":
            df[col] = df[col].astype(str)

    # Save dashboard-ready aggregated summary tables (fast loading in Streamlit)
    df["year_month"] = df["request_date"].dt.to_period("M").astype(str)
    df["month_num"] = df["request_date"].dt.month
    df["year"] = df["request_date"].dt.year

    monthly_agg = (
        df.groupby(["year_month", "district", "department", "service_type"], observed=True)
        .agg(
            requests=("request_id", "count"),
            closed=("service_status", lambda s: int((s == "Closed").sum())),
            pending_open=("service_status", lambda s: int(s.isin(["Open", "Pending"]).sum())),
            sla_breaches=("sla_breached", "sum"),
            grievances=("grievance_flag", "sum"),
            grievances_closed=("grievance_closed", "sum"),
            tat_sum=("turnaround_time", "sum"),
            tat_count=("turnaround_time", "count"),
        )
        .reset_index()
    )
    monthly_agg.to_parquet(tables_dir / "dashboard_monthly_agg.parquet", index=False)

    # 1. Service Request Distribution
    svc_counts = df["service_type"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(svc_counts.index, svc_counts.values, color=PALETTE_PRIMARY)
    ax.set_title("1. Citizen Service Request Volume by Service Type (2024–2025)")
    ax.set_xlabel("Total Cleaned Service Requests")
    ax.set_ylabel("Service Type")
    for b in bars:
        ax.text(b.get_width() + 1200, b.get_y() + b.get_height() / 2, f"{int(b.get_width()):,}", va="center", fontsize=8.5)
    ax.set_xlim(0, svc_counts.max() * 1.15)
    _save_fig(fig, charts_dir / "eda_01_service_distribution.png")

    # 2. District-wise Request Distribution
    dist_counts = df["district"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    colors = [PALETTE_ACCENT if v > dist_counts.median() else PALETTE_PRIMARY for v in dist_counts.values]
    bars = ax.barh(dist_counts.index, dist_counts.values, color=colors)
    ax.set_title("2. District-Wise Citizen Service Request Distribution")
    ax.set_xlabel("Total Service Requests")
    ax.set_ylabel("Delhi District")
    for b in bars:
        ax.text(b.get_width() + 900, b.get_y() + b.get_height() / 2, f"{int(b.get_width()):,}", va="center", fontsize=8.5)
    ax.set_xlim(0, dist_counts.max() * 1.15)
    _save_fig(fig, charts_dir / "eda_02_district_distribution.png")

    # 3. Department-wise Service Demand & Completion Rate
    dept_stats = (
        df.groupby("department")
        .agg(
            requests=("request_id", "count"),
            sla_breach_rate=("sla_breached", "mean"),
            completion_rate=("service_status", lambda s: float((s == "Closed").mean())),
        )
        .sort_values("requests", ascending=False)
    )
    dept_stats.to_csv(tables_dir / "eda_department_summary.csv")
    fig, ax1 = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(dept_stats))
    ax1.bar(x, dept_stats["requests"], color=PALETTE_PRIMARY, width=0.55, label="Total Requests")
    ax1.set_ylabel("Total Requests", color=PALETTE_PRIMARY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dept_stats.index, rotation=20, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x, dept_stats["sla_breach_rate"] * 100, color=PALETTE_RED, marker="o", linewidth=2.2, label="SLA Breach Rate (%)")
    ax2.set_ylabel("SLA Breach Rate (%)", color=PALETTE_RED)
    ax1.set_title("3. Department-Wise Demand vs. SLA Breach Rate")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    _save_fig(fig, charts_dir / "eda_03_department_demand.png")

    # 4. Office-wise Turnaround Time (33 Zonal Offices)
    off_stats = (
        df.groupby("office_code")
        .agg(
            avg_tat=("turnaround_time", "mean"),
            median_tat=("turnaround_time", "median"),
            sla_breach_rate=("sla_breached", "mean"),
            requests=("request_id", "count"),
        )
        .sort_values("avg_tat", ascending=True)
    )
    off_stats.to_csv(tables_dir / "eda_office_summary.csv")
    fig, ax = plt.subplots(figsize=(11, 7.2))
    bar_colors = [PALETTE_RED if v > off_stats["avg_tat"].quantile(0.75) else (PALETTE_TEAL if v < off_stats["avg_tat"].quantile(0.25) else PALETTE_PRIMARY) for v in off_stats["avg_tat"]]
    ax.barh(off_stats.index, off_stats["avg_tat"], color=bar_colors)
    ax.axvline(off_stats["avg_tat"].mean(), color="black", linestyle="--", linewidth=1.2, label=f"Mean Office Avg TAT ({off_stats['avg_tat'].mean():.1f}d)")
    ax.set_title("4. Office-Wise Average Turnaround Time Across 33 Zonal Offices")
    ax.set_xlabel("Average Turnaround Time (Days, Winsorized)")
    ax.set_ylabel("Zonal Office Code")
    ax.legend(loc="lower right")
    _save_fig(fig, charts_dir / "eda_04_office_turnaround_time.png")

    # 5. Monthly Service Request Trends
    monthly_tot = df.groupby("year_month").agg(requests=("request_id", "count"), sla_breach=("sla_breached", "mean")).reset_index()
    monthly_tot.to_csv(tables_dir / "eda_monthly_trends.csv", index=False)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.plot(monthly_tot["year_month"], monthly_tot["requests"], marker="o", color=PALETTE_PRIMARY, linewidth=2.3, label="Monthly Requests")
    ax.fill_between(monthly_tot["year_month"], monthly_tot["requests"], alpha=0.12, color=PALETTE_PRIMARY)
    ax.set_title("5. Monthly Citizen Service Request Volume Trend (Jan 2024 – Dec 2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Service Requests")
    plt.xticks(rotation=45, ha="right")
    ax.legend(loc="upper left")
    _save_fig(fig, charts_dir / "eda_05_monthly_trends.png")

    # 6. Seasonal Demand Patterns (Month x Service Type Normalized Heatmap)
    season_pivot = df.pivot_table(index="service_type", columns="month_num", values="request_id", aggfunc="count", fill_value=0)
    season_norm = season_pivot.div(season_pivot.mean(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    sns.heatmap(season_norm, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "Relative Demand Index (1.0 = Monthly Mean)"})
    ax.set_title("6. Seasonal Demand Index by Service Type & Calendar Month")
    ax.set_xlabel("Calendar Month (1=Jan ... 12=Dec)")
    ax.set_ylabel("Service Type")
    _save_fig(fig, charts_dir / "eda_06_seasonal_patterns.png")

    # 7. SLA Breach Distribution (Service Type vs District)
    sla_pivot = df.pivot_table(index="service_type", columns="district", values="sla_breached", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(12, 6.0))
    sns.heatmap(sla_pivot, annot=True, fmt=".1f", cmap="RdYlGn_r", ax=ax, cbar_kws={"label": "SLA Breach Rate (%)"})
    ax.set_title("7. SLA Breach Rate (%) Across Service Types and Delhi Districts")
    ax.set_xlabel("District")
    ax.set_ylabel("Service Type")
    plt.xticks(rotation=30, ha="right")
    _save_fig(fig, charts_dir / "eda_07_sla_breach_heatmap.png")

    # 8. Grievance & Grievance Closure Analysis
    griev_svc = (
        df.groupby("service_type")
        .agg(
            grievance_rate=("grievance_flag", "mean"),
            grievance_closure_rate=("grievance_closed", "mean"),
        )
        .sort_values("grievance_rate", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    y = np.arange(len(griev_svc))
    ax.barh(y - 0.18, griev_svc["grievance_rate"] * 100, height=0.35, color=PALETTE_RED, label="Grievance Rate (%)")
    ax.barh(y + 0.18, griev_svc["grievance_closure_rate"] * 100, height=0.35, color=PALETTE_TEAL, label="Grievance Closure Rate (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(griev_svc.index)
    ax.set_xlabel("Percentage (%)")
    ax.set_title("8. Grievance Escalation Rate vs. Grievance Closure Rate by Service Type")
    ax.legend(loc="lower right")
    _save_fig(fig, charts_dir / "eda_08_grievance_analysis.png")

    # 9. Missing-Value Analysis (Before vs After Cleaning)
    qa_df = pd.read_csv(tables_dir / "phase2_before_after_quality.csv")
    qa_plot = qa_df[(qa_df["raw_missing_pct"] > 0) | (qa_df["clean_missing_pct"] > 0)].copy()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(qa_plot))
    ax.bar(x - 0.18, qa_plot["raw_missing_pct"], width=0.35, color=PALETTE_ACCENT, label="Raw Dataset (%)")
    ax.bar(x + 0.18, qa_plot["clean_missing_pct"], width=0.35, color=PALETTE_TEAL, label="Cleaned Dataset (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(qa_plot["column"], rotation=25, ha="right")
    ax.set_ylabel("Missing Values (%)")
    ax.set_title("9. Missing Value Profile: Before vs. After Cleaning Pipeline")
    ax.legend()
    _save_fig(fig, charts_dir / "eda_09_missing_values_comparison.png")

    # 10. Outlier Analysis (Uncapped vs Winsorized Turnaround Time by Service Type)
    valid_tat = df[df["turnaround_time"].notna()].sample(n=min(120000, int(df["turnaround_time"].notna().sum())), random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.boxplot(data=valid_tat, y="service_type", x="turnaround_time_uncapped", ax=axes[0], color=PALETTE_ACCENT, fliersize=2)
    axes[0].set_title("10a. Uncapped Valid Turnaround Time (Outliers Visible)")
    axes[0].set_xlabel("Turnaround Time (Days)")
    axes[0].set_ylabel("Service Type")

    sns.boxplot(data=valid_tat, y="service_type", x="turnaround_time", ax=axes[1], color=PALETTE_TEAL, fliersize=2)
    axes[1].set_title("10b. Winsorized Turnaround Time (99.5th Pct Capped)")
    axes[1].set_xlabel("Turnaround Time (Days)")
    axes[1].set_ylabel("")
    axes[1].set_yticklabels([])
    _save_fig(fig, charts_dir / "eda_10_outlier_analysis.png")

    # 11. Correlation Heatmap (Entity-Level Behavioral Features)
    corr_cols = [
        "recency_days", "frequency", "total_operational_value", "avg_operational_value",
        "request_growth_rate", "seasonal_demand_ratio", "avg_turnaround_time",
        "median_turnaround_time", "sla_breach_rate", "grievance_rate",
        "grievance_closure_rate", "pending_request_rate", "service_completion_rate",
        "digital_adoption_rate",
    ]
    corr_mat = entity_df[corr_cols].corr()
    corr_mat.to_csv(tables_dir / "eda_feature_correlation.csv")
    fig, ax = plt.subplots(figsize=(11.5, 9.0))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7.5})
    ax.set_title("11. Entity-Level Behavioral Feature Correlation Heatmap (n=396 Units)")
    plt.xticks(rotation=35, ha="right")
    _save_fig(fig, charts_dir / "eda_11_correlation_heatmap.png")

    # 12. Turnaround Time Distribution (Raw Skewed vs Log1p Transformed)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    tat_vals = valid_tat["turnaround_time"].to_numpy()
    axes[0].hist(tat_vals, bins=50, color=PALETTE_PRIMARY, edgecolor="white", alpha=0.88)
    axes[0].axvline(np.mean(tat_vals), color=PALETTE_RED, linestyle="--", label=f"Mean: {np.mean(tat_vals):.1f}d")
    axes[0].axvline(np.median(tat_vals), color=PALETTE_TEAL, linestyle="-", label=f"Median: {np.median(tat_vals):.1f}d")
    axes[0].set_title("12a. Raw Turnaround Time Distribution (Right-Skewed)")
    axes[0].set_xlabel("Turnaround Time (Days)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    log_tat = np.log1p(tat_vals)
    axes[1].hist(log_tat, bins=45, color=PALETTE_TEAL, edgecolor="white", alpha=0.88)
    axes[1].set_title("12b. Log-Transformed Turnaround Time: log1p(TAT)")
    axes[1].set_xlabel("log(1 + Turnaround Time)")
    axes[1].set_ylabel("Frequency")
    _save_fig(fig, charts_dir / "eda_12_turnaround_distribution.png")

    # 13. Service Category Performance Comparison (Volume vs SLA Breach vs TAT)
    svc_perf = (
        df.groupby("service_type")
        .agg(
            volume=("request_id", "count"),
            avg_tat=("turnaround_time", "mean"),
            median_tat=("turnaround_time", "median"),
            sla_breach_rate=("sla_breached", "mean"),
            grievance_rate=("grievance_flag", "mean"),
            pending_rate=("service_status", lambda s: float(s.isin(["Open", "Pending"]).mean())),
        )
        .reset_index()
    )
    svc_perf.to_csv(tables_dir / "eda_service_performance.csv", index=False)

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    scatter = ax.scatter(
        svc_perf["avg_tat"],
        svc_perf["sla_breach_rate"] * 100,
        s=svc_perf["volume"] / 140,
        c=svc_perf["grievance_rate"] * 100,
        cmap="YlOrRd",
        alpha=0.85,
        edgecolors="black",
        linewidth=0.8,
    )
    for _, r in svc_perf.iterrows():
        ax.annotate(r["service_type"], (r["avg_tat"], r["sla_breach_rate"] * 100), xytext=(5, 4), textcoords="offset points", fontsize=8)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Grievance Rate (%)")
    ax.set_title("13. Service Performance Matrix: Turnaround Time vs. SLA Breach (Bubble = Volume)")
    ax.set_xlabel("Average Turnaround Time (Days)")
    ax.set_ylabel("SLA Breach Rate (%)")
    _save_fig(fig, charts_dir / "eda_13_service_performance_matrix.png")

    # Compute & store exact EDA observations
    tat_skewness = float(pd.Series(tat_vals).skew())
    log_tat_skewness = float(pd.Series(log_tat).skew())
    observations = {
        "total_cleaned_requests": int(len(df)),
        "top_service_by_volume": str(svc_counts.index[-1]),
        "top_service_volume": int(svc_counts.iloc[-1]),
        "lowest_service_by_volume": str(svc_counts.index[0]),
        "lowest_service_volume": int(svc_counts.iloc[0]),
        "top_district": str(dist_counts.index[-1]),
        "top_district_volume": int(dist_counts.iloc[-1]),
        "lowest_district": str(dist_counts.index[0]),
        "lowest_district_volume": int(dist_counts.iloc[0]),
        "slowest_office": str(off_stats.index[-1]),
        "slowest_office_avg_tat": round(float(off_stats["avg_tat"].iloc[-1]), 2),
        "fastest_office": str(off_stats.index[0]),
        "fastest_office_avg_tat": round(float(off_stats["avg_tat"].iloc[0]), 2),
        "overall_avg_tat": round(float(df["turnaround_time"].mean()), 2),
        "overall_median_tat": round(float(df["turnaround_time"].median()), 2),
        "overall_sla_breach_rate_pct": round(float(df["sla_breached"].mean() * 100), 2),
        "overall_grievance_rate_pct": round(float(df["grievance_flag"].mean() * 100), 2),
        "overall_grievance_closure_rate_pct": round(float(df["grievance_closed"].mean() * 100), 2),
        "overall_completion_rate_pct": round(float((df["service_status"] == "Closed").mean() * 100), 2),
        "overall_pending_open_rate_pct": round(float(df["service_status"].isin(["Open", "Pending"]).mean() * 100), 2),
        "tat_skewness_raw": round(tat_skewness, 3),
        "tat_skewness_log1p": round(log_tat_skewness, 3),
        "peak_month": str(monthly_tot.loc[monthly_tot["requests"].idxmax(), "year_month"]),
        "peak_month_requests": int(monthly_tot["requests"].max()),
        "trough_month": str(monthly_tot.loc[monthly_tot["requests"].idxmin(), "year_month"]),
        "trough_month_requests": int(monthly_tot["requests"].min()),
    }
    with open(reports_dir / "phase4_eda_observations.json", "w", encoding="utf-8") as f:
        json.dump(observations, f, indent=2)

    logger.info("Phase 4 EDA complete: 13 charts saved to %s", charts_dir)
    return observations


if __name__ == "__main__":
    run_eda()
