"""Phase 3: Behavioral Feature Engineering Pipeline.

Defines a consistent entity grain: Service Delivery Unit (office_code x service_type)
across Delhi Municipal Corporation's 33 zonal offices and 12 citizen services (396 units).
Also computes multi-grain summaries (District, Department, Office, Service Type) to
justify the chosen segmentation grain.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils import ensure_directories, get_logger, load_config, resolve_path

logger = get_logger(__name__)


def compute_entity_features(
    df: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate request-level cleaned data into entity-level behavioral features.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned request-level dataframe.
    reference_date : pd.Timestamp, optional
        Reference date for recency calculation (defaults to max request_date in df).

    Returns
    -------
    pd.DataFrame
        One row per Service Delivery Unit (office_code x service_type) with RFM and
        operational KPI features.
    """
    if df.empty:
        raise ValueError("Input dataframe for feature engineering is empty.")

    work = df.copy()
    for col in ["office_code", "service_type", "district", "department", "service_status", "application_channel", "service_priority"]:
        if str(work[col].dtype) == "category":
            work[col] = work[col].astype(str)

    max_dt = pd.Timestamp(work["request_date"].max())
    min_dt = pd.Timestamp(work["request_date"].min())
    ref_dt = reference_date if reference_date is not None else max_dt
    mid_dt = min_dt + (max_dt - min_dt) / 2

    work["entity_id"] = work["office_code"] + " | " + work["service_type"]
    work["is_closed"] = (work["service_status"] == "Closed").astype(np.int8)
    work["is_pending_open"] = work["service_status"].isin(["Open", "Pending"]).astype(np.int8)
    work["is_digital"] = work["application_channel"].isin(["Web Portal", "Mobile App"]).astype(np.int8)
    work["is_second_half"] = (work["request_date"] >= mid_dt).astype(np.int8)
    work["req_month"] = work["request_date"].dt.to_period("M")
    work["req_quarter"] = work["request_date"].dt.quarter

    n_months = max(1, int(work["req_month"].nunique()))

    grouped = work.groupby("entity_id", sort=True)
    base = grouped.agg(
        office_code=("office_code", "first"),
        district=("district", "first"),
        department=("department", "first"),
        service_type=("service_type", "first"),
        sla_days=("sla_days", "first"),
        service_priority=("service_priority", "first"),
        latest_request_date=("request_date", "max"),
        frequency=("request_id", "count"),
        unique_citizens=("citizen_id", "nunique"),
        total_operational_value=("service_value", "sum"),
        avg_operational_value=("service_value", "mean"),
        avg_turnaround_time=("turnaround_time", "mean"),
        median_turnaround_time=("turnaround_time", "median"),
        p90_turnaround_time=("turnaround_time", lambda s: float(np.nanpercentile(s.dropna(), 90)) if s.notna().any() else np.nan),
        sla_breach_count=("sla_breached", "sum"),
        grievance_count=("grievance_flag", "sum"),
        grievance_closed_count=("grievance_closed", "sum"),
        closed_count=("is_closed", "sum"),
        pending_count=("is_pending_open", "sum"),
        digital_count=("is_digital", "sum"),
        second_half_count=("is_second_half", "sum"),
    ).reset_index()

    base["recency_days"] = (ref_dt - base["latest_request_date"]).dt.days.astype(float)
    base["first_half_count"] = base["frequency"] - base["second_half_count"]
    base["request_growth_rate"] = np.where(
        base["first_half_count"] > 0,
        (base["second_half_count"] - base["first_half_count"]) / base["first_half_count"],
        0.0,
    )
    base["monthly_demand_avg"] = base["frequency"] / float(n_months)

    # Seasonal demand peak-to-mean ratio across calendar quarters
    q_counts = work.groupby(["entity_id", "req_quarter"]).size().unstack(fill_value=0)
    q_mean = q_counts.mean(axis=1).replace(0, np.nan)
    q_peak_ratio = (q_counts.max(axis=1) / q_mean).fillna(1.0)
    base["seasonal_demand_ratio"] = base["entity_id"].map(q_peak_ratio).astype(float)

    base["sla_breach_rate"] = base["sla_breach_count"] / base["frequency"]
    base["grievance_rate"] = base["grievance_count"] / base["frequency"]
    base["grievance_closure_rate"] = np.where(
        base["grievance_count"] > 0,
        base["grievance_closed_count"] / base["grievance_count"],
        1.0,
    )
    base["pending_request_rate"] = base["pending_count"] / base["frequency"]
    base["service_completion_rate"] = base["closed_count"] / base["frequency"]
    base["digital_adoption_rate"] = base["digital_count"] / base["frequency"]

    # Fill rare NaN turnaround metrics with group service-level median
    for col in ["avg_turnaround_time", "median_turnaround_time", "p90_turnaround_time"]:
        svc_med = base.groupby("service_type")[col].transform("median")
        base[col] = base[col].fillna(svc_med).fillna(base[col].median())

    return base


def build_feature_definitions() -> pd.DataFrame:
    """Return formal documentation of every engineered feature."""
    defs = [
        ("entity_id", "Identifier", "Unique Service Delivery Unit key: office_code | service_type."),
        ("recency_days", "RFM - Recency", "Days elapsed between the entity's latest service request and period reference date."),
        ("frequency", "RFM - Frequency", "Total citizen service requests received by the entity during the period."),
        ("total_operational_value", "RFM - Value Proxy", "Sum of operational service_value index (derived from priority tier & digital channel; NOT financial revenue)."),
        ("avg_operational_value", "Operational Value", "Mean operational service_value per request."),
        ("request_growth_rate", "Demand Dynamics", "Relative change in request volume from first half to second half of the period."),
        ("monthly_demand_avg", "Demand Volume", "Mean monthly request volume across active months in the period."),
        ("seasonal_demand_ratio", "Seasonality", "Ratio of peak quarterly request count to mean quarterly request count."),
        ("avg_turnaround_time", "Efficiency", "Mean valid Winsorized turnaround time (days) for terminal resolved requests."),
        ("median_turnaround_time", "Efficiency", "Median valid turnaround time (days), robust to right-skewed tail."),
        ("p90_turnaround_time", "Efficiency Tail", "90th percentile turnaround time (days) capturing service delay tail risk."),
        ("sla_breach_rate", "Compliance", "Share of requests exceeding the service's mandated sla_days threshold."),
        ("grievance_rate", "Citizen Friction", "Share of requests generating a citizen escalation/grievance."),
        ("grievance_closure_rate", "Responsiveness", "Share of lodged grievances successfully closed."),
        ("pending_request_rate", "Backlog", "Share of requests currently Open or Pending."),
        ("service_completion_rate", "Throughput", "Share of requests reaching Closed status."),
        ("digital_adoption_rate", "Channel Mix", "Share of requests submitted via Web Portal or Mobile App."),
    ]
    return pd.DataFrame(defs, columns=["feature_name", "category", "definition"])


def run_feature_engineering(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load cleaned dataset, compute entity features & multi-grain summaries, and persist."""
    cfg = cfg or load_config()
    ensure_directories(cfg)

    cleaned_path = resolve_path(cfg["paths"]["cleaned_data"])
    entity_path = resolve_path(cfg["paths"]["entity_features"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])

    logger.info("Loading cleaned dataset from %s...", cleaned_path)
    df = pd.read_parquet(cleaned_path)
    ref_date = pd.Timestamp(cfg["project"]["reference_date"])

    entity_df = compute_entity_features(df, reference_date=ref_date)
    entity_df.to_parquet(entity_path, index=False)
    entity_df.to_csv(tables_dir / "entity_features.csv", index=False)

    # Save feature definitions & summary statistics
    build_feature_definitions().to_csv(tables_dir / "phase3_feature_definitions.csv", index=False)

    numeric_cols = entity_df.select_dtypes(include=[np.number]).columns.tolist()
    summary_stats = entity_df[numeric_cols].describe().T.reset_index().rename(columns={"index": "feature"})
    summary_stats.to_csv(tables_dir / "phase3_feature_summary_stats.csv", index=False)

    # Multi-grain comparison table to document grain choice
    grain_summary = pd.DataFrame(
        [
            {"grain": "District", "n_entities": int(df["district"].nunique()), "avg_requests_per_entity": round(len(df) / df["district"].nunique(), 1), "suitability": "Too coarse (11 units); hides intra-district office & service variation."},
            {"grain": "Department", "n_entities": int(df["department"].nunique()), "avg_requests_per_entity": round(len(df) / df["department"].nunique(), 1), "suitability": "Too coarse (6 units); cannot support cluster differentiation."},
            {"grain": "Office", "n_entities": int(df["office_code"].nunique()), "avg_requests_per_entity": round(len(df) / df["office_code"].nunique(), 1), "suitability": "Moderate (33 units); mixes fast certificates with slow building approvals."},
            {"grain": "Service Type", "n_entities": int(df["service_type"].nunique()), "avg_requests_per_entity": round(len(df) / df["service_type"].nunique(), 1), "suitability": "Too coarse (12 units); masks underperforming zonal offices."},
            {"grain": "Office x Service Type (Selected)", "n_entities": int(len(entity_df)), "avg_requests_per_entity": round(len(df) / len(entity_df), 1), "suitability": "Optimal operational grain (396 units): pinpoints exact service bottlenecks at specific zonal offices with ~1,990 requests/unit."},
        ]
    )
    grain_summary.to_csv(tables_dir / "phase3_grain_comparison.csv", index=False)

    logger.info("Phase 3 Feature Engineering complete: %d entities x %d columns", entity_df.shape[0], entity_df.shape[1])
    return entity_df


if __name__ == "__main__":
    run_feature_engineering()
