"""Phase 2: Data Cleaning & Preprocessing Pipeline.

Implements deterministic, auditable business rules for:
- Invalid record filtering & request_id deduplication
- Multi-format date parsing
- Free-text status standardization & missing-closure-date rules
- Legacy office code harmonization
- Categorical standardization
- Turnaround time recalculation, outlier flagging, and Winsorization
- Before-and-after data quality audit reporting
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.data.generate_dataset import OFFICE_CODE_LEGACY_MAP
from src.utils import ensure_directories, get_logger, load_config, resolve_path

logger = get_logger(__name__)

STATUS_CANONICAL_MAP: dict[str, str] = {
    "closed": "Closed",
    "completed": "Closed",
    "done": "Closed",
    "resolved": "Closed",
    "open": "Open",
    "in progress": "Open",
    "in-progress": "Open",
    "under review": "Open",
    "pending": "Pending",
    "pending review": "Pending",
    "waitlist": "Pending",
    "on hold": "Pending",
    "rejected": "Rejected",
    "reject": "Rejected",
    "cancelled": "Cancelled",
    "canceled": "Cancelled",
}

CHANNEL_CANONICAL_MAP: dict[str, str] = {
    "web portal": "Web Portal",
    "web_portal": "Web Portal",
    "web": "Web Portal",
    "mobile app": "Mobile App",
    "mobile_app": "Mobile App",
    "csc center": "CSC Center",
    "walk-in": "Walk-in",
    "walk in": "Walk-in",
    "helpline 1533": "Helpline 1533",
}

DISTRICT_CANONICAL_MAP: dict[str, str] = {
    "north west": "North West",
    "south": "South",
    "south delhi": "South",
    "west": "West",
    "east": "East",
    "south west": "South West",
    "central": "Central",
    "north": "North",
    "north east": "North East",
    "shahdara": "Shahdara",
    "south east": "South East",
    "new delhi": "New Delhi",
}


def run_preprocessing(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute Phase 2 cleaning pipeline and save cleaned dataset + audit reports."""
    cfg = cfg or load_config()
    ensure_directories(cfg)

    raw_path = resolve_path(cfg["paths"]["raw_data"])
    cleaned_path = resolve_path(cfg["paths"]["cleaned_data"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    logger.info("Loading raw dataset from %s...", raw_path)
    df = pd.read_parquet(raw_path)
    initial_rows = len(df)
    initial_missing = df.isna().sum().to_dict()

    audit_steps: list[dict[str, Any]] = []

    def log_step(step_name: str, before: int, after: int, details: str) -> None:
        audit_steps.append(
            {
                "step": step_name,
                "rows_before": int(before),
                "rows_after": int(after),
                "rows_affected_or_removed": int(before - after),
                "details": details,
            }
        )
        logger.info("%s | before=%d after=%d | %s", step_name, before, after, details)

    # 1. Drop records missing primary key request_id or invalid service_type == 'UNKNOWN'
    n_before = len(df)
    valid_pk_svc = df["request_id"].notna() & (df["service_type"].astype(str).str.strip().str.upper() != "UNKNOWN")
    df = df.loc[valid_pk_svc].copy()
    log_step(
        "1_remove_invalid_pk_or_service",
        n_before,
        len(df),
        "Removed records with null request_id or UNKNOWN service_type",
    )

    # 2. Parse request_date & closure_date across mixed formats
    n_before = len(df)
    df["request_date"] = pd.to_datetime(df["request_date"], format="mixed", errors="coerce")
    df["closure_date"] = pd.to_datetime(df["closure_date"], format="mixed", errors="coerce")
    df = df.loc[df["request_date"].notna()].copy()
    ref_date = pd.Timestamp(cfg["project"]["reference_date"])
    df = df.loc[df["request_date"] <= ref_date].copy()
    log_step(
        "2_parse_and_validate_dates",
        n_before,
        len(df),
        "Parsed mixed date formats and removed unparseable/future request_dates",
    )

    # 3. Standardize categorical fields (district, application_channel, office_code)
    df["district"] = (
        df["district"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(DISTRICT_CANONICAL_MAP)
        .fillna(df["district"].astype(str).str.strip().str.title())
    )
    df["application_channel"] = (
        df["application_channel"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(CHANNEL_CANONICAL_MAP)
        .fillna("Other")
    )

    legacy_hits = int(df["office_code"].isin(OFFICE_CODE_LEGACY_MAP).sum())
    df["office_code_legacy_flag"] = df["office_code"].isin(OFFICE_CODE_LEGACY_MAP).astype(np.int8)
    df["office_code"] = df["office_code"].replace(OFFICE_CODE_LEGACY_MAP)
    log_step(
        "3_harmonize_categories_and_offices",
        len(df),
        len(df),
        f"Standardized districts/channels and remapped {legacy_hits} legacy office_code records",
    )

    # 4. Standardize free-text service_status & apply missing-closure-date business rules
    raw_status_clean = df["service_status"].fillna("").astype(str).str.strip().str.lower()
    df["service_status"] = raw_status_clean.map(STATUS_CANONICAL_MAP)

    # Business rule for null/unmapped status: NEVER assume completed without closure_date
    unmapped_mask = df["service_status"].isna()
    n_unmapped = int(unmapped_mask.sum())
    df.loc[unmapped_mask & df["closure_date"].notna(), "service_status"] = "Closed"
    df.loc[unmapped_mask & df["closure_date"].isna(), "service_status"] = "Pending"

    # Business rule: Closed/Rejected/Cancelled without closure_date cannot be treated as completed;
    # reclassify unverified 'Closed' without closure_date to 'Pending'
    closed_no_date = (df["service_status"] == "Closed") & df["closure_date"].isna()
    n_closed_no_date = int(closed_no_date.sum())
    df["missing_closure_reclassified_flag"] = closed_no_date.astype(np.int8)
    df.loc[closed_no_date, "service_status"] = "Pending"

    # Business rule: Open/Pending applications must not carry closure_date or turnaround_time
    active_mask = df["service_status"].isin(["Open", "Pending"])
    df.loc[active_mask, "closure_date"] = pd.NaT

    log_step(
        "4_standardize_status_and_closure_rules",
        len(df),
        len(df),
        f"Standardized status ({n_unmapped} null resolved by closure rule; {n_closed_no_date} Closed-without-date reclassified to Pending)",
    )

    # 5. Deduplicate on request_id (prefer rows with non-null closure_date & valid TAT)
    n_before = len(df)
    df["_has_closure"] = df["closure_date"].notna().astype(int)
    df = df.sort_values(["request_id", "_has_closure"], ascending=[True, False])
    df = df.drop_duplicates(subset=["request_id"], keep="first").drop(columns=["_has_closure"]).reset_index(drop=True)
    log_step(
        "5_deduplicate_request_id",
        n_before,
        len(df),
        "Deduplicated records on request_id retaining most complete record",
    )

    # 6. Turnaround time recalculation, invalid value cleanup, and Winsorization
    raw_tat_series = df["turnaround_time"].copy()
    invalid_raw_tat_count = int(((raw_tat_series < 0) | (raw_tat_series > 365)).sum())

    terminal_mask = df["service_status"].isin(["Closed", "Rejected", "Cancelled"]) & df["closure_date"].notna()
    valid_date_order = terminal_mask & (df["closure_date"] >= df["request_date"])

    # Recalculate exact turnaround time only where valid
    df["turnaround_time"] = np.nan
    recomputed_tat = (df.loc[valid_date_order, "closure_date"] - df.loc[valid_date_order, "request_date"]).dt.days.astype(float)
    df.loc[valid_date_order, "turnaround_time"] = recomputed_tat

    # Cap/flag extreme system glitches > max_valid_tat_days (365 days)
    max_tat = float(cfg["preprocessing"]["max_valid_tat_days"])
    extreme_glitch = df["turnaround_time"] > max_tat
    n_glitch = int(extreme_glitch.sum())
    df.loc[extreme_glitch, "turnaround_time"] = np.nan

    # Statistical outlier flagging (IQR per service_type) & 99.5th percentile Winsorization
    valid_tat_mask = df["turnaround_time"].notna()
    upper_q = float(cfg["preprocessing"]["winsorize_upper_quantile"])
    cap_value = float(df.loc[valid_tat_mask, "turnaround_time"].quantile(upper_q))

    q1 = df.groupby("service_type")["turnaround_time"].transform(lambda s: s.quantile(0.25))
    q3 = df.groupby("service_type")["turnaround_time"].transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    df["is_tat_outlier"] = (valid_tat_mask & (df["turnaround_time"] > (q3 + 1.5 * iqr))).astype(np.int8)
    n_outliers = int(df["is_tat_outlier"].sum())

    df["turnaround_time_uncapped"] = df["turnaround_time"]
    df.loc[valid_tat_mask, "turnaround_time"] = np.minimum(df.loc[valid_tat_mask, "turnaround_time"], cap_value)

    log_step(
        "6_turnaround_time_validation_and_winsorization",
        len(df),
        len(df),
        f"Cleaned {invalid_raw_tat_count} invalid raw TATs, nulled {n_glitch} >{max_tat}d glitches, flagged {n_outliers} IQR outliers, Winsorized at 99.5th pct ({cap_value:.1f}d)",
    )

    # 7. Recompute consistent SLA breach indicator & operational helper columns
    elapsed_days = np.where(
        df["turnaround_time_uncapped"].notna(),
        df["turnaround_time_uncapped"].to_numpy(),
        (ref_date - df["request_date"]).dt.days.to_numpy(dtype=float),
    )
    df["sla_breached"] = (elapsed_days > df["sla_days"].to_numpy(dtype=float)).astype(np.int8)
    df["grievance_flag"] = df["grievance_flag"].fillna(0).astype(np.int8)
    # Ensure grievance_closed is NaN when grievance_flag == 0
    df.loc[df["grievance_flag"] == 0, "grievance_closed"] = np.nan

    # Compact memory-friendly dtypes before saving
    for col in ["service_type", "department", "office_code", "district", "service_status", "application_channel", "service_priority"]:
        df[col] = df[col].astype("category")

    df.to_parquet(cleaned_path, index=False, compression="snappy")
    logger.info("Saved cleaned dataset (%d rows) -> %s", len(df), cleaned_path)

    # Before-and-After Quality Comparison
    final_missing = df.isna().sum().to_dict()
    comparison_rows = []
    for col in [
        "request_id", "citizen_id", "service_type", "department", "office_code",
        "district", "request_date", "closure_date", "turnaround_time",
        "service_status", "application_channel", "grievance_flag",
        "grievance_closed", "sla_days", "sla_breached", "service_priority", "service_value"
    ]:
        comparison_rows.append(
            {
                "column": col,
                "raw_missing_count": int(initial_missing.get(col, 0)),
                "raw_missing_pct": round(float(initial_missing.get(col, 0) / initial_rows * 100), 3),
                "clean_missing_count": int(final_missing.get(col, 0)),
                "clean_missing_pct": round(float(final_missing.get(col, 0) / len(df) * 100), 3),
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(tables_dir / "phase2_before_after_quality.csv", index=False)

    audit_df = pd.DataFrame(audit_steps)
    audit_df.to_csv(tables_dir / "phase2_cleaning_audit_log.csv", index=False)

    status_dist = df["service_status"].value_counts().to_dict()
    summary = {
        "initial_rows": int(initial_rows),
        "cleaned_rows": int(len(df)),
        "rows_removed_total": int(initial_rows - len(df)),
        "removal_pct": round(float((initial_rows - len(df)) / initial_rows * 100), 2),
        "legacy_office_codes_harmonized": int(legacy_hits),
        "closed_without_date_reclassified": int(n_closed_no_date),
        "invalid_raw_tat_fixed": int(invalid_raw_tat_count),
        "iqr_tat_outliers_flagged": int(n_outliers),
        "winsorization_cap_days": round(cap_value, 2),
        "unique_districts_clean": int(df["district"].nunique()),
        "unique_departments_clean": int(df["department"].nunique()),
        "unique_services_clean": int(df["service_type"].nunique()),
        "unique_offices_clean": int(df["office_code"].nunique()),
        "status_distribution": {str(k): int(v) for k, v in status_dist.items()},
    }
    with open(reports_dir / "phase2_cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    run_preprocessing()
