"""Synthetic Citizen Service Request Dataset Generator (800,000 Records).

Clearly Disclosed Synthetic Data:
    Public open data investigation across OGD India (data.gov.in), Delhi Government /
    MCD / NDMC portals, and CPGRAMS confirmed that no row-level citizen service request
    dataset (~800k records with office codes, SLAs, timestamps, and grievance flags) is
    publicly available due to PII and administrative constraints. This module generates
    a realistic, reproducible synthetic dataset simulating the fictional Delhi Municipal
    Corporation IT Cell over 2024-01-01 to 2025-12-31.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.utils import ensure_directories, get_logger, load_config, resolve_path

logger = get_logger(__name__)


@dataclass(frozen=True)
class ServiceSpec:
    service_type: str
    department: str
    sla_days: int
    service_priority: str
    priority_weight: int
    base_tat_median: float
    base_demand_weight: float
    seasonality_profile: str  # "monsoon", "tax_q1_q4", "summer", "steady"


SERVICE_CATALOG: list[ServiceSpec] = [
    ServiceSpec("Property Tax Assessment", "Revenue & Property Tax", 15, "High", 4, 8.5, 1.45, "tax_q1_q4"),
    ServiceSpec("Property Mutation Certificate", "Revenue & Property Tax", 21, "High", 4, 15.0, 0.75, "tax_q1_q4"),
    ServiceSpec("Birth Certificate Issuance", "Civil Registration & Vital Records", 7, "Critical", 5, 4.2, 1.35, "steady"),
    ServiceSpec("Death Certificate Issuance", "Civil Registration & Vital Records", 7, "Critical", 5, 4.0, 0.85, "steady"),
    ServiceSpec("Sanitation & Waste Complaint", "Public Health & Sanitation", 3, "Critical", 5, 2.8, 1.65, "monsoon"),
    ServiceSpec("Vector Control & Fogging", "Public Health & Sanitation", 5, "Medium", 3, 4.5, 0.70, "monsoon"),
    ServiceSpec("Water Connection & Metering", "Water Supply & Drainage", 14, "High", 4, 11.5, 1.05, "summer"),
    ServiceSpec("Stormwater Drain Desilting", "Water Supply & Drainage", 7, "High", 4, 6.2, 0.90, "monsoon"),
    ServiceSpec("Trade License Renewal", "Licensing & Urban Compliance", 10, "Medium", 3, 6.8, 0.95, "tax_q1_q4"),
    ServiceSpec("Building Plan Approval", "Licensing & Urban Compliance", 30, "High", 4, 24.5, 0.65, "steady"),
    ServiceSpec("Streetlight Repair", "Civic Amenities & Parks", 4, "Medium", 3, 3.4, 1.15, "monsoon"),
    ServiceSpec("Park Maintenance Request", "Civic Amenities & Parks", 10, "Low", 2, 7.5, 0.55, "summer"),
]

DISTRICTS: dict[str, dict[str, Any]] = {
    "North West": {"code": "NW", "demand_mult": 1.35, "tat_mult": 1.25},
    "South": {"code": "SO", "demand_mult": 1.30, "tat_mult": 0.92},
    "West": {"code": "WE", "demand_mult": 1.25, "tat_mult": 1.22},
    "East": {"code": "EA", "demand_mult": 1.15, "tat_mult": 1.08},
    "South West": {"code": "SW", "demand_mult": 1.10, "tat_mult": 1.02},
    "Central": {"code": "CN", "demand_mult": 0.95, "tat_mult": 0.85},
    "North": {"code": "NO", "demand_mult": 0.90, "tat_mult": 1.05},
    "North East": {"code": "NE", "demand_mult": 1.05, "tat_mult": 1.28},
    "Shahdara": {"code": "SH", "demand_mult": 0.95, "tat_mult": 1.06},
    "South East": {"code": "SE", "demand_mult": 1.00, "tat_mult": 0.95},
    "New Delhi": {"code": "ND", "demand_mult": 0.65, "tat_mult": 0.78},
}

# Six offices undergo administrative re-codification on 2025-04-01
OFFICE_CODE_LEGACY_MAP: dict[str, str] = {
    "OLD-CN-1": "DMC-CN-01",
    "OLD-SO-2": "DMC-SO-02",
    "OLD-EA-1": "DMC-EA-01",
    "OLD-NW-3": "DMC-NW-03",
    "OLD-WE-2": "DMC-WE-02",
    "OLD-SH-1": "DMC-SH-01",
}
CANONICAL_TO_LEGACY: dict[str, str] = {v: k for k, v in OFFICE_CODE_LEGACY_MAP.items()}


def _build_office_service_grid(rng: np.random.Generator) -> pd.DataFrame:
    """Create the 33 offices x 12 services = 396 Service Delivery Units with archetypes."""
    rows: list[dict[str, Any]] = []
    archetypes = [
        "high_eff_core",
        "overburdened",
        "consistent",
        "emerging_digital",
        "low_engagement",
    ]

    for dist_name, d_info in DISTRICTS.items():
        d_code = d_info["code"]
        for idx in range(1, 4):
            office_code = f"DMC-{d_code}-{idx:02d}"
            # Office-level systematic performance variance (some offices unusually slow)
            office_tat_bias = float(rng.uniform(0.82, 1.32))
            if (d_code in {"NW", "NE", "WE"} and idx in {2, 3}) or (d_code == "NO" and idx == 3):
                office_tat_bias *= 1.25  # deliberately slow offices for management hypothesis
            office_demand_bias = float(rng.uniform(0.75, 1.25))

            for svc in SERVICE_CATALOG:
                # Assign behavioral archetype deterministically + stochastically so
                # realistic multi-dimensional clusters exist cleanly
                if svc.service_type in {"Park Maintenance Request", "Vector Control & Fogging"} and d_info["demand_mult"] < 1.0:
                    arch = "low_engagement" if rng.random() < 0.72 else "consistent"
                elif svc.service_type in {"Sanitation & Waste Complaint", "Building Plan Approval", "Water Connection & Metering"} and office_tat_bias > 1.15:
                    arch = "overburdened" if rng.random() < 0.75 else "consistent"
                elif svc.service_type in {"Birth Certificate Issuance", "Death Certificate Issuance", "Property Tax Assessment"} and d_info["tat_mult"] <= 1.02:
                    arch = "high_eff_core" if rng.random() < 0.72 else "consistent"
                elif svc.service_type in {"Trade License Renewal", "Water Connection & Metering", "Property Tax Assessment"} and d_code in {"EA", "SH", "SE", "SW"}:
                    arch = "emerging_digital" if rng.random() < 0.65 else "consistent"
                else:
                    arch = str(rng.choice(archetypes, p=[0.20, 0.20, 0.28, 0.16, 0.16]))

                # Archetype multipliers
                if arch == "high_eff_core":
                    vol_mult, tat_mult, pend_rate, griev_rate, growth_2025 = 1.65, 0.68, 0.035, 0.045, 1.08
                elif arch == "overburdened":
                    vol_mult, tat_mult, pend_rate, griev_rate, growth_2025 = 1.50, 1.75, 0.145, 0.220, 1.18
                elif arch == "consistent":
                    vol_mult, tat_mult, pend_rate, griev_rate, growth_2025 = 1.00, 0.95, 0.055, 0.075, 1.04
                elif arch == "emerging_digital":
                    vol_mult, tat_mult, pend_rate, griev_rate, growth_2025 = 0.85, 0.88, 0.060, 0.080, 1.48
                else:  # low_engagement
                    vol_mult, tat_mult, pend_rate, griev_rate, growth_2025 = 0.38, 1.15, 0.080, 0.095, 0.90

                # Simulate realistic 2025 intervention in East & Shahdara improving turnaround
                tat_2025_factor = 0.78 if d_code in {"EA", "SH"} and arch == "overburdened" else (
                    1.15 if d_code in {"NW", "WE"} and arch in {"consistent", "overburdened"} else 1.0
                )

                raw_weight = (
                    d_info["demand_mult"]
                    * office_demand_bias
                    * svc.base_demand_weight
                    * vol_mult
                )

                rows.append(
                    {
                        "district": dist_name,
                        "office_code": office_code,
                        "department": svc.department,
                        "service_type": svc.service_type,
                        "sla_days": svc.sla_days,
                        "service_priority": svc.service_priority,
                        "priority_weight": svc.priority_weight,
                        "base_tat_median": svc.base_tat_median,
                        "seasonality_profile": svc.seasonality_profile,
                        "archetype": arch,
                        "tat_factor": d_info["tat_mult"] * office_tat_bias * tat_mult,
                        "tat_2025_factor": tat_2025_factor,
                        "pend_rate": pend_rate,
                        "griev_rate": griev_rate,
                        "growth_2025": growth_2025,
                        "raw_weight": raw_weight,
                    }
                )
    return pd.DataFrame(rows)


def _seasonal_day_weights(dates: pd.DatetimeIndex, profile: str) -> np.ndarray:
    months = dates.month.to_numpy()
    w = np.ones(len(dates), dtype=np.float64)
    if profile == "monsoon":
        w = np.where(np.isin(months, [7, 8, 9]), 1.75, np.where(np.isin(months, [6, 10]), 1.25, 0.80))
    elif profile == "tax_q1_q4":
        w = np.where(np.isin(months, [1, 2, 3, 10, 11, 12]), 1.45, 0.72)
    elif profile == "summer":
        w = np.where(np.isin(months, [4, 5, 6]), 1.55, 0.85)
    else:
        w = np.where(np.isin(months, [11, 12, 1, 2]), 1.05, 0.97)
    return w


def generate_raw_dataset(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Generate ~800,000 raw citizen service request records with realistic anomalies."""
    cfg = cfg or load_config()
    ensure_directories(cfg)

    seed = int(cfg["project"]["random_seed"])
    rng = np.random.default_rng(seed)

    gen_cfg = cfg["data_generation"]
    n_base = int(gen_cfg["n_records"] * (1.0 - float(gen_cfg["duplicate_rate"])))
    n_dups = int(gen_cfg["n_records"]) - n_base

    start_dt = pd.Timestamp(gen_cfg["start_date"])
    end_dt = pd.Timestamp(gen_cfg["end_date"])
    all_days = pd.date_range(start_dt, end_dt, freq="D")
    n_days = len(all_days)
    is_2025_day = np.asarray(all_days >= pd.Timestamp("2025-01-01"))

    logger.info("Building 396-unit Delhi Municipal Corporation office-service grid...")
    grid = _build_office_service_grid(rng)
    unit_probs = grid["raw_weight"].to_numpy()
    unit_probs = unit_probs / unit_probs.sum()

    logger.info("Sampling %d base service requests across 2024-2025...", n_base)
    unit_idx = rng.choice(len(grid), size=n_base, p=unit_probs)

    # Vectorized date sampling per seasonality profile + 2025 growth shift
    req_day_idx = np.empty(n_base, dtype=np.int32)
    profiles = grid["seasonality_profile"].to_numpy()[unit_idx]
    growth_factors = grid["growth_2025"].to_numpy()[unit_idx]

    # Precompute daily probability vectors per profile & growth bucket
    for prof in ["monsoon", "tax_q1_q4", "summer", "steady"]:
        base_w = _seasonal_day_weights(all_days, prof)
        mask_prof = profiles == prof
        if not np.any(mask_prof):
            continue
        # Bucket growth slightly so sampling stays vectorized and ultra-fast
        g_vals = growth_factors[mask_prof]
        g_bins = np.round(g_vals, 1)
        for gb in np.unique(g_bins):
            sub_mask = mask_prof.copy()
            sub_mask[mask_prof] = g_bins == gb
            day_w = base_w * np.where(is_2025_day, gb, 1.0)
            day_p = day_w / day_w.sum()
            count = int(sub_mask.sum())
            req_day_idx[sub_mask] = rng.choice(n_days, size=count, p=day_p)

    # Low engagement units have slightly older recency tail in late 2025
    arch_arr = grid["archetype"].to_numpy()[unit_idx]
    low_eng_late = (arch_arr == "low_engagement") & (req_day_idx > n_days - 45)
    req_day_idx[low_eng_late] -= rng.integers(30, 120, size=int(low_eng_late.sum()))
    req_day_idx = np.clip(req_day_idx, 0, n_days - 1)

    req_dates = all_days.to_numpy()[req_day_idx]
    is_2025_req = pd.DatetimeIndex(req_dates) >= pd.Timestamp("2025-01-01")

    # Request & anonymized citizen IDs
    req_ids = np.array([f"DMC-{2024 + int(y)}-{i + 1000000:07d}" for i, y in enumerate(is_2025_req)], dtype=object)
    # ~320k unique anonymized citizens generating ~800k requests
    citizen_nums = rng.integers(100000, 420000, size=n_base)
    citizen_ids = np.array([f"CIT-{c:06d}" for c in citizen_nums], dtype=object)

    districts = grid["district"].to_numpy()[unit_idx].astype(object)
    offices = grid["office_code"].to_numpy()[unit_idx].astype(object)
    departments = grid["department"].to_numpy()[unit_idx].astype(object)
    services = grid["service_type"].to_numpy()[unit_idx].astype(object)
    sla_days = grid["sla_days"].to_numpy()[unit_idx].astype(np.int32)
    priorities = grid["service_priority"].to_numpy()[unit_idx].astype(object)

    base_tat = grid["base_tat_median"].to_numpy()[unit_idx]
    tat_factor = grid["tat_factor"].to_numpy()[unit_idx]
    tat_2025 = grid["tat_2025_factor"].to_numpy()[unit_idx]
    effective_median_tat = base_tat * tat_factor * np.where(is_2025_req, tat_2025, 1.0)

    # Skewed lognormal turnaround times (sigma=0.68 gives realistic heavy right tail)
    tat_raw = np.exp(np.log(np.maximum(effective_median_tat, 0.5)) + rng.normal(0.0, 0.68, size=n_base))
    tat_days = np.maximum(0, np.round(tat_raw)).astype(np.float64)

    # Application channels (digital shift in 2025 + emerging_digital higher portal/mobile share)
    channels = np.empty(n_base, dtype=object)
    ch_names = np.array(["Web Portal", "Mobile App", "CSC Center", "Walk-in", "Helpline 1533"], dtype=object)
    ch_base = rng.choice(ch_names, size=n_base, p=[0.32, 0.24, 0.18, 0.16, 0.10])
    channels[:] = ch_base
    em_mask = (arch_arr == "emerging_digital") & is_2025_req
    channels[em_mask] = rng.choice(ch_names, size=int(em_mask.sum()), p=[0.42, 0.36, 0.10, 0.07, 0.05])

    # Status assignment with realistic open/pending/rejected/cancelled shares
    pend_probs = grid["pend_rate"].to_numpy()[unit_idx]
    # Recent requests in Dec 2025 are naturally much more likely to still be Open/Pending
    days_to_ref = np.asarray((end_dt - pd.DatetimeIndex(req_dates)).days)
    recent_open_boost = np.where(days_to_ref <= 10, 0.35, np.where(days_to_ref <= 25, 0.12, 0.0))
    eff_pend_prob = np.clip(pend_probs + recent_open_boost, 0.01, 0.75)

    u_status = rng.random(n_base)
    status_canonical = np.full(n_base, "Closed", dtype=object)
    is_open_pending = u_status < eff_pend_prob
    is_rejected = (u_status >= eff_pend_prob) & (u_status < eff_pend_prob + 0.032)
    is_cancelled = (u_status >= eff_pend_prob + 0.032) & (u_status < eff_pend_prob + 0.048)

    open_split = rng.random(int(is_open_pending.sum())) < 0.45
    open_labels = np.where(open_split, "Open", "Pending")
    status_canonical[is_open_pending] = open_labels
    status_canonical[is_rejected] = "Rejected"
    status_canonical[is_cancelled] = "Cancelled"

    # Compute closure dates for Closed / Rejected / Cancelled (and leave NaT for Open/Pending)
    req_ts = pd.to_datetime(req_dates)
    closure_ts = pd.Series(pd.NaT, index=np.arange(n_base), dtype="datetime64[ns]")
    resolved_mask = ~is_open_pending
    closure_calc = req_ts[resolved_mask] + pd.to_timedelta(tat_days[resolved_mask], unit="D")
    # Cap legitimate closure dates at reference end_dt (if > end_dt, mark Open/Pending naturally or cap)
    over_ref = closure_calc > end_dt
    # Reassign overflow closed records that truly haven't finished yet as Pending
    res_indices = np.where(resolved_mask)[0]
    overflow_idx = res_indices[over_ref]
    status_canonical[overflow_idx] = "Pending"
    tat_days[overflow_idx] = np.nan

    still_resolved = ~np.isin(np.arange(n_base), overflow_idx) & resolved_mask
    closure_ts.iloc[still_resolved] = req_ts[still_resolved] + pd.to_timedelta(tat_days[still_resolved], unit="D")
    tat_days[is_open_pending] = np.nan

    # SLA breached (for closed/resolved: tat > sla; for open/pending: elapsed > sla)
    elapsed_days = np.where(
        np.isnan(tat_days),
        np.asarray((end_dt - req_ts).days, dtype=float),
        tat_days,
    )
    sla_breached = (elapsed_days > sla_days).astype(int)

    # Grievances: higher when SLA breached or overburdened archetype
    base_griev = grid["griev_rate"].to_numpy()[unit_idx]
    griev_prob = np.clip(base_griev + 0.14 * sla_breached, 0.01, 0.65)
    grievance_flag = (rng.random(n_base) < griev_prob).astype(int)

    grievance_closed = np.full(n_base, np.nan, dtype=np.float64)
    g_mask = grievance_flag == 1
    # Overburdened units have lower grievance closure rate
    g_close_prob = np.where(arch_arr == "overburdened", 0.68, np.where(arch_arr == "high_eff_core", 0.94, 0.85))
    g_closed_vals = (rng.random(int(g_mask.sum())) < g_close_prob[g_mask]).astype(float)
    grievance_closed[g_mask] = g_closed_vals

    # Service operational value proxy (priority_weight * complexity + digital factor, NOT financial revenue)
    # Kept clean as service_priority + operational_value_score
    service_value = (
        grid["priority_weight"].to_numpy()[unit_idx].astype(np.float64) * 20.0
        + np.where(np.isin(channels, ["Web Portal", "Mobile App"]), 10.0, 0.0)
        + rng.normal(0, 3.0, size=n_base)
    )
    service_value = np.round(np.clip(service_value, 10.0, 120.0), 2)

    df = pd.DataFrame(
        {
            "request_id": req_ids,
            "citizen_id": citizen_ids,
            "service_type": services,
            "department": departments,
            "office_code": offices,
            "district": districts,
            "request_date": req_ts.strftime("%Y-%m-%d").to_numpy(dtype=object),
            "closure_date": closure_ts.dt.strftime("%Y-%m-%d").to_numpy(dtype=object),
            "turnaround_time": tat_days,
            "service_status": status_canonical,
            "application_channel": channels,
            "grievance_flag": grievance_flag,
            "grievance_closed": grievance_closed,
            "sla_days": sla_days,
            "sla_breached": sla_breached,
            "service_priority": priorities,
            "service_value": service_value,
        }
    )

    logger.info("Injecting realistic raw data quality anomalies...")
    # 1. Office codes changing mid-year (before 2025-04-01 use legacy code for 6 offices)
    rename_cutoff = pd.Timestamp(gen_cfg["office_rename_date"])
    pre_rename = req_ts < rename_cutoff
    for canon_code, legacy_code in CANONICAL_TO_LEGACY.items():
        m = pre_rename & (df["office_code"].to_numpy() == canon_code)
        df.loc[m, "office_code"] = legacy_code

    # 2. Missing closure dates on a small fraction of Closed rows (anomaly!)
    closed_idx = np.where(df["service_status"].to_numpy() == "Closed")[0]
    anom_miss_n = int(len(closed_idx) * float(gen_cfg["missing_closure_closed_anomaly_rate"]))
    anom_miss_idx = rng.choice(closed_idx, size=anom_miss_n, replace=False)
    df.loc[anom_miss_idx, "closure_date"] = None
    df.loc[anom_miss_idx, "turnaround_time"] = np.nan

    # 3. Inconsistent free-text status values
    status_variants = {
        "Closed": ["Closed", "CLOSED", "closed ", "Completed", "Done", "Resolved"],
        "Open": ["Open", "OPEN", "open", "In Progress", "in-progress", "Under Review"],
        "Pending": ["Pending", "PENDING", "pending review", "Waitlist", "On Hold"],
        "Rejected": ["Rejected", "REJECTED", "Reject"],
        "Cancelled": ["Cancelled", "Canceled", "CANCELLED"],
    }
    raw_status = df["service_status"].to_numpy().copy()
    messy_mask = rng.random(n_base) < 0.24
    for canon, variants in status_variants.items():
        sub = messy_mask & (raw_status == canon)
        cnt = int(sub.sum())
        if cnt > 0:
            raw_status[sub] = rng.choice(variants[1:], size=cnt)
    # Small missing status noise
    null_st_idx = rng.choice(n_base, size=int(n_base * 0.002), replace=False)
    raw_status[null_st_idx] = None
    df["service_status"] = raw_status

    # 4. Inconsistent categorical casing/whitespace for district & application_channel
    dist_arr = df["district"].to_numpy().copy()
    d_mess = rng.random(n_base) < 0.06
    dist_arr[d_mess] = np.where(
        rng.random(int(d_mess.sum())) < 0.5,
        np.char.lower(dist_arr[d_mess].astype(str)),
        np.char.upper(dist_arr[d_mess].astype(str)),
    )
    # Also "South Delhi" alias on 1% of South
    south_alias = (df["district"].to_numpy() == "South") & (rng.random(n_base) < 0.04)
    dist_arr[south_alias] = "South Delhi"
    df["district"] = dist_arr

    ch_arr = df["application_channel"].to_numpy().copy()
    ch_mess = rng.random(n_base) < 0.05
    ch_arr[ch_mess] = np.where(
        ch_arr[ch_mess] == "Web Portal", "web_portal",
        np.where(ch_arr[ch_mess] == "Mobile App", "mobile app ", ch_arr[ch_mess]),
    )
    df["application_channel"] = ch_arr

    # 5. Mixed date formats on ~8% of rows
    req_d_arr = df["request_date"].to_numpy().copy()
    fmt_idx = rng.choice(n_base, size=int(n_base * 0.08), replace=False)
    parsed_fmt = pd.to_datetime(req_d_arr[fmt_idx])
    half = len(fmt_idx) // 2
    req_d_arr[fmt_idx[:half]] = parsed_fmt[:half].strftime("%d/%m/%Y").to_numpy(dtype=object)
    req_d_arr[fmt_idx[half:]] = parsed_fmt[half:].strftime("%d-%b-%Y").to_numpy(dtype=object)
    df["request_date"] = req_d_arr

    # 6. Invalid turnaround times & extreme outliers (~1% total)
    out_n = int(n_base * float(gen_cfg["outlier_rate"]))
    out_idx = rng.choice(closed_idx, size=out_n, replace=False)
    neg_n = out_n // 5
    df.loc[out_idx[:neg_n], "turnaround_time"] = rng.integers(-7, 0, size=neg_n).astype(float)
    df.loc[out_idx[neg_n : 2 * neg_n], "turnaround_time"] = rng.integers(420, 1400, size=neg_n).astype(float)
    # Genuine heavy-tail outliers (120 to 320 days)
    df.loc[out_idx[2 * neg_n :], "turnaround_time"] = rng.integers(120, 320, size=out_n - 2 * neg_n).astype(float)

    # 7. Small percentage of corrupted / invalid records (~0.12%)
    bad_n = int(n_base * 0.0012)
    bad_idx = rng.choice(n_base, size=bad_n, replace=False)
    df.loc[bad_idx[: bad_n // 3], "request_id"] = None
    df.loc[bad_idx[bad_n // 3 : 2 * (bad_n // 3)], "service_type"] = "UNKNOWN"
    df.loc[bad_idx[2 * (bad_n // 3) :], "request_date"] = "invalid_date"

    # 8. Inject ~1.5% duplicate records (exact + minor trailing whitespace duplicates)
    dup_indices = rng.choice(n_base, size=n_dups, replace=False)
    dup_df = df.iloc[dup_indices].copy()
    # Make 30% of duplicates have slightly different casing in district so exact row dedup wouldn't catch them without request_id dedup
    sub_dup_n = int(len(dup_df) * 0.30)
    dup_df.iloc[:sub_dup_n, dup_df.columns.get_loc("district")] = (
        dup_df.iloc[:sub_dup_n]["district"].astype(str).str.strip().str.upper()
    )

    df_full = pd.concat([df, dup_df], ignore_index=True)
    # Shuffle deterministically
    perm = rng.permutation(len(df_full))
    df_full = df_full.iloc[perm].reset_index(drop=True)

    raw_path = resolve_path(cfg["paths"]["raw_data"])
    sample_path = resolve_path(cfg["paths"]["raw_data_csv_sample"])
    df_full.to_parquet(raw_path, index=False, compression="snappy")
    df_full.head(5000).to_csv(sample_path, index=False)

    logger.info(
        "Generated %d raw records -> %s (and 5,000-row sample -> %s)",
        len(df_full),
        raw_path,
        sample_path,
    )
    return df_full


def build_data_dictionary() -> pd.DataFrame:
    """Return formal data dictionary for the citizen service request dataset."""
    specs = [
        ("request_id", "string", "Unique citizen service request identifier (e.g., DMC-2024-1000000).", "None (Primary Key)"),
        ("citizen_id", "string", "Anonymized citizen identifier (CIT-XXXXXX). No real PII.", "Anonymized ID"),
        ("service_type", "string", "Specific municipal citizen service requested (12 core service types).", "Categorical"),
        ("department", "string", "Municipal department responsible for delivering the service (6 departments).", "Categorical"),
        ("office_code", "string", "Zonal office identifier; includes 6 legacy codes used prior to 2025-04-01.", "Categorical"),
        ("district", "string", "Delhi administrative district (11 districts).", "Categorical"),
        ("request_date", "date/string", "Date the citizen submitted the service request (mixed string formats in raw).", "Date"),
        ("closure_date", "date/string", "Date the request reached terminal resolution (missing for Open/Pending).", "Date"),
        ("turnaround_time", "float", "Days elapsed between request submission and closure.", "Days"),
        ("service_status", "string", "Current workflow status (messy free-text in raw; standardized in Phase 2).", "Categorical"),
        ("application_channel", "string", "Submission channel (Web Portal, Mobile App, CSC Center, Walk-in, Helpline 1533).", "Categorical"),
        ("grievance_flag", "int (0/1)", "Indicator (1 = citizen lodged a follow-up grievance/escalation, 0 = none).", "Binary Flag"),
        ("grievance_closed", "float (0/1/NaN)", "Whether lodged grievance was resolved (1 = yes, 0 = no, NaN = no grievance).", "Binary Flag"),
        ("sla_days", "int", "Mandated Service Level Agreement turnaround threshold for the service type.", "Days"),
        ("sla_breached", "int (0/1)", "Indicator (1 = turnaround/elapsed time exceeded sla_days, 0 = within SLA).", "Binary Flag"),
        ("service_priority", "string", "Operational priority tier (Critical, High, Medium, Low).", "Ordinal"),
        ("service_value", "float", "Operational service value proxy (derived from priority weight & digital channel; NOT financial revenue).", "Index Score"),
    ]
    return pd.DataFrame(specs, columns=["column_name", "dtype", "description", "unit_or_domain"])


def run_data_understanding(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Produce Phase 1 initial data quality assessment, summary tables, and data dictionary."""
    cfg = cfg or load_config()
    ensure_directories(cfg)
    raw_path = resolve_path(cfg["paths"]["raw_data"])
    if not raw_path.exists():
        df = generate_raw_dataset(cfg)
    else:
        df = pd.read_parquet(raw_path)

    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    data_dict = build_data_dictionary()
    data_dict.to_csv(tables_dir / "data_dictionary.csv", index=False)

    # Initial missing values & data types
    missing_df = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dt) for dt in df.dtypes],
            "missing_count": [int(df[c].isna().sum()) for c in df.columns],
            "missing_pct": [round(float(df[c].isna().mean() * 100), 3) for c in df.columns],
            "n_unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )
    missing_df.to_csv(tables_dir / "phase1_initial_quality_profile.csv", index=False)

    parsed_dates = pd.to_datetime(df["request_date"], format="mixed", errors="coerce")
    summary = {
        "dataset_type": "Synthetic (reproducible simulation due to unavailability of 800k row-level Delhi municipal OGD dataset)",
        "total_records": int(len(df)),
        "total_columns": int(df.shape[1]),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_request_ids": int(df["request_id"].dropna().duplicated().sum()),
        "unique_service_types_raw": int(df["service_type"].nunique(dropna=True)),
        "unique_departments_raw": int(df["department"].nunique(dropna=True)),
        "unique_districts_raw": int(df["district"].nunique(dropna=True)),
        "unique_office_codes_raw": int(df["office_code"].nunique(dropna=True)),
        "unique_status_values_raw": int(df["service_status"].nunique(dropna=True)),
        "unparseable_request_dates": int(parsed_dates.isna().sum()),
        "min_request_date": str(parsed_dates.min().date()) if parsed_dates.notna().any() else None,
        "max_request_date": str(parsed_dates.max().date()) if parsed_dates.notna().any() else None,
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / (1024 ** 2)), 2),
    }

    with open(reports_dir / "phase1_data_understanding_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Phase 1 Data Understanding complete: %s", summary)
    return summary


if __name__ == "__main__":
    run_data_understanding()
