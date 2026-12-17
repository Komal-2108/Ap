"""Phase 7, 8 & 9: Model Comparison, Final Segment Profiling, and Business Recommendations."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import silhouette_score

from src.segmentation.kmeans_clustering import transform_with_existing_prep
from src.utils import ensure_directories, get_logger, load_config, resolve_path

logger = get_logger(__name__)

KPI_COLS_FOR_TESTING = [
    "frequency",
    "total_operational_value",
    "median_turnaround_time",
    "sla_breach_rate",
    "grievance_rate",
    "grievance_closure_rate",
    "pending_request_rate",
    "request_growth_rate",
    "digital_adoption_rate",
]


def _check_kpi_separation(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Run Kruskal-Wallis H-test across segments for each operational KPI."""
    rows = []
    groups_labels = df[label_col].unique()
    for kpi in KPI_COLS_FOR_TESTING:
        samples = [df.loc[df[label_col] == g, kpi].dropna().to_numpy() for g in groups_labels]
        samples = [s for s in samples if len(s) > 1]
        if len(samples) >= 2:
            h_stat, p_val = stats.kruskal(*samples)
            # Eta-squared approximation for Kruskal-Wallis: (H - k + 1) / (n - k)
            n = len(df)
            k = len(samples)
            eta_sq = max(0.0, (float(h_stat) - k + 1) / max(1, n - k))
        else:
            h_stat, p_val, eta_sq = 0.0, 1.0, 0.0
        rows.append(
            {
                "kpi": kpi,
                "kruskal_h": round(float(h_stat), 2),
                "p_value": float(p_val),
                "effect_size_eta_sq": round(eta_sq, 4),
                "meaningfully_different": bool(p_val < 0.01 and eta_sq >= 0.06),
            }
        )
    return pd.DataFrame(rows)


def _build_recommendations(profile_df: pd.DataFrame) -> pd.DataFrame:
    """Generate concrete, metric-grounded recommendations for every final segment."""
    action_catalog = {
        "Operationally Challenged Units": {
            "recommended_action": "Deploy automated SLA escalation alerts, temporary task-force reallocation, and bottleneck root-cause triage.",
            "implementation_strategy": "Integrate real-time 48-hour pre-SLA warning triggers in the DMC IT workflow portal; shift 20% cross-zonal case-processing capacity from low-utilization units; mandate weekly pendency clearance drives.",
            "estimated_cost_band": "Medium-High (Planning Assumption: workflow automation config + temporary staff reallocation)",
            "expected_operational_benefit": "Faster backlog clearance, reduced citizen repeat grievances, and lower statutory SLA non-compliance.",
            "measurable_kpi": "SLA Breach Rate & Pending Request Rate",
            "target_improvement": "Reduce SLA breach rate by 15 percentage points and pending rate by 30% within 6 months (planning target).",
            "timeline": "Months 1–6 (Immediate Triage + Workflow Rollout)",
        },
        "High-Efficiency Core Units": {
            "recommended_action": "Standardize as Centers of Excellence and automate straight-through digital processing for routine approvals.",
            "implementation_strategy": "Document standard operating procedures (SOPs) from top-performing offices; introduce zero-touch e-verification for Birth/Death/Property Tax renewals to preserve capacity as demand grows.",
            "estimated_cost_band": "Low-Medium (Planning Assumption: SOP replication + API e-KYC rules)",
            "expected_operational_benefit": "Sustains rapid turnaround while freeing clerical bandwidth to support overburdened zones.",
            "measurable_kpi": "Service Completion Rate & Median Turnaround Time",
            "target_improvement": "Maintain >=90% completion rate and reduce median TAT by 10% over 6 months (planning target).",
            "timeline": "Months 2–6 (Automation & SOP Scaling)",
        },
        "Emerging Digital Growers": {
            "recommended_action": "Scale cloud portal capacity, mobile UX self-service tracking, and proactive chatbot status notifications.",
            "implementation_strategy": "Pre-allocate server and reviewer capacity ahead of seasonal spikes; replace phone/walk-in status inquiries with automated WhatsApp/SMS milestone updates.",
            "estimated_cost_band": "Medium (Planning Assumption: portal scaling + notification gateway)",
            "expected_operational_benefit": "Absorbs rapid 2025+ digital demand growth without letting SLA breach rates creep upward.",
            "measurable_kpi": "Digital Adoption Rate & SLA Breach Rate",
            "target_improvement": "Increase digital self-service completion to >=75% while keeping SLA breach rate below 25% over 9 months (planning target).",
            "timeline": "Months 1–9 (Digital Scaling Roadmap)",
        },
        "Consistent Steady Performers": {
            "recommended_action": "Introduce lean continuous monitoring and cross-service multi-skilling during seasonal peaks.",
            "implementation_strategy": "Maintain baseline staffing with quarterly predictive demand forecasting (monsoon/tax quarters) so steady performers do not drift into backlog during peak months.",
            "estimated_cost_band": "Low (Planning Assumption: dashboard alerts + quarterly roster planning)",
            "expected_operational_benefit": "Prevents seasonal slippage and stabilizes district-wide service predictability.",
            "measurable_kpi": "Seasonal Peak SLA Adherence & Grievance Closure Rate",
            "target_improvement": "Improve grievance closure rate by 5 percentage points and cap seasonal TAT variance within 15% over 6 months (planning target).",
            "timeline": "Months 3–9 (Continuous Improvement)",
        },
        "Low-Engagement Niche Units": {
            "recommended_action": "Consolidate back-office processing into shared district hubs and run targeted citizen awareness campaigns.",
            "implementation_strategy": "Pool specialized reviewers (e.g., Park Maintenance, off-season Vector Control) at district-level hubs rather than keeping idle dedicated counters at all 33 offices; publish service availability via citizen portal.",
            "estimated_cost_band": "Low (Planning Assumption: counter consolidation + digital outreach)",
            "expected_operational_benefit": "Eliminates wasted fixed capacity on low-volume counters while preserving access for citizens.",
            "measurable_kpi": "Resource Utilization Ratio & Grievance Closure Rate",
            "target_improvement": "Reallocate 15–20% underutilized counter hours to overburdened services within 4 months (planning target).",
            "timeline": "Months 2–5 (Hub Consolidation)",
        },
    }

    recs = []
    for row in profile_df.itertuples():
        seg = row.segment_name
        template = action_catalog.get(seg, action_catalog["Consistent Steady Performers"])
        problem_desc = (
            f"Observed avg TAT of {row.avg_turnaround_time:.1f} days (median {row.median_turnaround_time:.1f}d), "
            f"SLA breach rate of {row.sla_breach_rate * 100:.1f}%, grievance rate of {row.grievance_rate * 100:.1f}%, "
            f"pending rate of {row.pending_request_rate * 100:.1f}%, and {row.request_growth_rate * 100:+.1f}% demand growth "
            f"across {row.entity_count} units ({row.volume_pct:.1f}% of volume)."
        )
        recs.append(
            {
                "segment_id": row.segment_id,
                "segment_name": seg,
                "existing_problem": problem_desc,
                "recommended_action": template["recommended_action"],
                "implementation_strategy": template["implementation_strategy"],
                "estimated_implementation_cost": template["estimated_cost_band"],
                "expected_operational_benefit": template["expected_operational_benefit"],
                "measurable_kpi": template["measurable_kpi"],
                "target_improvement": template["target_improvement"],
                "suggested_timeline": template["timeline"],
            }
        )
    return pd.DataFrame(recs)


def run_comparison_and_profiling(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compare RFM vs K-Means, select final model, profile segments, and create recommendations."""
    cfg = cfg or load_config()
    ensure_directories(cfg)

    rfm_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_rfm"]))
    km_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_kmeans"]))
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    charts_dir = resolve_path(cfg["paths"]["charts_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    with open(models_dir / "kmeans_metadata.json", "r", encoding="utf-8") as f:
        km_meta = json.load(f)
    scaler = joblib.load(models_dir / "kmeans_scaler.joblib")

    merged = km_df.merge(
        rfm_df[["entity_id", "R_score", "F_score", "V_score", "RFM_score_sum", "RFM_code", "rfm_segment"]],
        on="entity_id",
        how="inner",
    )

    X_scaled = transform_with_existing_prep(
        merged,
        km_meta["selected_features"],
        km_meta["log1p_transformed_features"],
        scaler,
    )

    sil_rfm = float(silhouette_score(X_scaled, merged["rfm_segment"]))
    sil_km = float(silhouette_score(X_scaled, merged["kmeans_segment"]))

    rfm_kpi_tests = _check_kpi_separation(merged, "rfm_segment")
    km_kpi_tests = _check_kpi_separation(merged, "kmeans_segment")
    rfm_kpi_tests["approach"] = "RFM"
    km_kpi_tests["approach"] = "K-Means"
    pd.concat([rfm_kpi_tests, km_kpi_tests], ignore_index=True).to_csv(
        tables_dir / "phase7_kpi_separation_tests.csv", index=False
    )

    rfm_min_pct = float(merged["rfm_segment"].value_counts(normalize=True).min() * 100)
    km_min_pct = float(merged["kmeans_segment"].value_counts(normalize=True).min() * 100)
    rfm_diff_kpis = int(rfm_kpi_tests["meaningfully_different"].sum())
    km_diff_kpis = int(km_kpi_tests["meaningfully_different"].sum())

    comparison_df = pd.DataFrame(
        [
            {
                "criterion": "Number of Segments",
                "rfm_segmentation": int(merged["rfm_segment"].nunique()),
                "kmeans_clustering": int(merged["kmeans_segment"].nunique()),
            },
            {
                "criterion": "Min Segment Size (%)",
                "rfm_segmentation": round(rfm_min_pct, 2),
                "kmeans_clustering": round(km_min_pct, 2),
            },
            {
                "criterion": "Behavioral Feature Silhouette Score",
                "rfm_segmentation": round(sil_rfm, 4),
                "kmeans_clustering": round(sil_km, 4),
            },
            {
                "criterion": "Meaningfully Different KPIs (out of 9, p<0.01 & eta^2>=0.06)",
                "rfm_segmentation": rfm_diff_kpis,
                "kmeans_clustering": km_diff_kpis,
            },
            {
                "criterion": "Operational Bottleneck Isolation",
                "rfm_segmentation": "Limited (groups high-demand efficient & SLA-breaching units together)",
                "kmeans_clustering": "High (explicitly isolates Operationally Challenged vs High-Efficiency Core)",
            },
            {
                "criterion": "Interpretability & Rule Transparency",
                "rfm_segmentation": "Very High (explicit R/F/V score thresholds)",
                "kmeans_clustering": "High (clear centroid KPI profiles & PCA projection)",
            },
            {
                "criterion": "Implementation Complexity",
                "rfm_segmentation": "Low (SQL/quantile rules)",
                "kmeans_clustering": "Moderate (scaling + Joblib model scoring)",
            },
        ]
    )
    comparison_df.to_csv(tables_dir / "phase7_model_comparison.csv", index=False)

    # Select final approach: K-Means if it has higher Silhouette, >=3 meaningfully different KPIs, and >=5% min segment size
    use_kmeans = (sil_km > sil_rfm) and (km_diff_kpis >= 3) and (km_min_pct >= float(cfg["segmentation"]["min_segment_share_pct"]))
    final_method = "K-Means Clustering" if use_kmeans else "RFM Segmentation"
    merged["final_segment"] = merged["kmeans_segment"] if use_kmeans else merged["rfm_segment"]

    # Assign deterministic segment_id sorted by request volume descending
    seg_order = (
        merged.groupby("final_segment")["frequency"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )
    seg_id_map = {name: f"SEG-{i + 1:02d}" for i, name in enumerate(seg_order)}
    merged["segment_id"] = merged["final_segment"].map(seg_id_map)

    merged.to_parquet(resolve_path(cfg["paths"]["entity_final"]), index=False)
    merged.to_csv(tables_dir / "entity_final_segments.csv", index=False)

    # Phase 8: Complete Segment Profile Table
    behavior_notes = {
        "Operationally Challenged Units": "High demand paired with severe turnaround delays, highest SLA breach rate, elevated pendency, and highest citizen grievances.",
        "High-Efficiency Core Units": "High request volume and operational priority handled with fast turnaround, low SLA breaches, and superior grievance closure.",
        "Emerging Digital Growers": "Rapidly accelerating demand (+2025 growth), highest Web/Mobile portal adoption, and moderate turnaround performance.",
        "Consistent Steady Performers": "Balanced demand volume, predictable seasonal flow, moderate SLA compliance, and steady closure rates.",
        "Low-Engagement Niche Units": "Low request frequency, sporadic/older recency tail, lower priority mix, and underutilized office capacity.",
    }

    profile = (
        merged.groupby(["segment_id", "final_segment"])
        .agg(
            entity_count=("entity_id", "count"),
            service_request_volume=("frequency", "sum"),
            avg_turnaround_time=("avg_turnaround_time", "mean"),
            median_turnaround_time=("median_turnaround_time", "median"),
            sla_breach_rate=("sla_breach_rate", "mean"),
            pending_request_rate=("pending_request_rate", "mean"),
            grievance_rate=("grievance_rate", "mean"),
            grievance_closure_rate=("grievance_closure_rate", "mean"),
            request_growth_rate=("request_growth_rate", "mean"),
            digital_adoption_rate=("digital_adoption_rate", "mean"),
        )
        .reset_index()
        .rename(columns={"final_segment": "segment_name"})
        .sort_values("segment_id")
    )
    profile["entity_pct"] = (profile["entity_count"] / len(merged) * 100).round(2)
    profile["volume_pct"] = (profile["service_request_volume"] / profile["service_request_volume"].sum() * 100).round(2)
    profile["key_behavioral_characteristics"] = profile["segment_name"].map(behavior_notes).fillna("Distinct behavioral profile across volume, SLA, and growth.")
    profile.to_csv(tables_dir / "phase8_final_segment_profile.csv", index=False)

    # Phase 8 Visualizations
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    p_plot = profile.sort_values("entity_count", ascending=True)

    axes[0, 0].barh(p_plot["segment_name"], p_plot["volume_pct"], color="#1B4965")
    axes[0, 0].set_title("Share of Total Citizen Request Volume (%)")
    axes[0, 0].set_xlabel("Volume Share (%)")
    for idx, r in enumerate(p_plot.itertuples()):
        axes[0, 0].text(r.volume_pct + 0.6, idx, f"{r.volume_pct:.1f}% ({r.entity_count} units)", va="center", fontsize=8.5)
    axes[0, 0].set_xlim(0, p_plot["volume_pct"].max() * 1.28)

    axes[0, 1].barh(p_plot["segment_name"], p_plot["sla_breach_rate"] * 100, color="#AE2012")
    axes[0, 1].set_title("Average SLA Breach Rate (%) by Segment")
    axes[0, 1].set_xlabel("SLA Breach Rate (%)")
    for idx, r in enumerate(p_plot.itertuples()):
        axes[0, 1].text(r.sla_breach_rate * 100 + 0.8, idx, f"{r.sla_breach_rate * 100:.1f}%", va="center", fontsize=8.5)
    axes[0, 1].set_xlim(0, (p_plot["sla_breach_rate"] * 100).max() * 1.2)

    axes[1, 0].barh(p_plot["segment_name"], p_plot["avg_turnaround_time"], color="#CA6702")
    axes[1, 0].set_title("Average Turnaround Time (Days) by Segment")
    axes[1, 0].set_xlabel("Avg Turnaround Time (Days)")
    for idx, r in enumerate(p_plot.itertuples()):
        axes[1, 0].text(r.avg_turnaround_time + 0.4, idx, f"{r.avg_turnaround_time:.1f}d", va="center", fontsize=8.5)
    axes[1, 0].set_xlim(0, p_plot["avg_turnaround_time"].max() * 1.2)

    axes[1, 1].barh(p_plot["segment_name"], p_plot["request_growth_rate"] * 100, color="#2A9D8F")
    axes[1, 1].axvline(0, color="black", linewidth=0.9)
    axes[1, 1].set_title("Half-over-Half Request Growth Rate (%) by Segment")
    axes[1, 1].set_xlabel("Growth Rate (%)")
    for idx, r in enumerate(p_plot.itertuples()):
        axes[1, 1].text(r.request_growth_rate * 100 + 0.8, idx, f"{r.request_growth_rate * 100:+.1f}%", va="center", fontsize=8.5)
    axes[1, 1].set_xlim(min(-5, (p_plot["request_growth_rate"] * 100).min() - 5), (p_plot["request_growth_rate"] * 100).max() * 1.25)

    fig.suptitle(f"Final Segment Operational Profiles ({final_method})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(charts_dir / "seg_01_kpi_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Normalized KPI Heatmap across Segments
    heat_cols = [
        "avg_turnaround_time", "sla_breach_rate", "pending_request_rate",
        "grievance_rate", "grievance_closure_rate", "request_growth_rate", "digital_adoption_rate"
    ]
    heat_df = profile.set_index("segment_name")[heat_cols]
    heat_z = (heat_df - heat_df.mean()) / heat_df.std(ddof=0).replace(0, 1)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    sns.heatmap(heat_z, annot=heat_df.round(2), fmt="", cmap="RdYlGn_r", center=0, ax=ax, cbar_kws={"label": "Relative Z-Score Across Segments"})
    ax.set_title("Segment Behavioral Fingerprint (Annotations = Actual KPI Values, Color = Z-Score)")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(charts_dir / "seg_02_segment_fingerprint_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Phase 9: Business Recommendations
    recs_df = _build_recommendations(profile)
    recs_df.to_csv(tables_dir / "phase9_business_recommendations.csv", index=False)

    summary = {
        "selected_final_method": final_method,
        "rfm_silhouette": round(sil_rfm, 4),
        "kmeans_silhouette": round(sil_km, 4),
        "rfm_meaningful_kpis": rfm_diff_kpis,
        "kmeans_meaningful_kpis": km_diff_kpis,
        "rfm_min_segment_pct": round(rfm_min_pct, 2),
        "kmeans_min_segment_pct": round(km_min_pct, 2),
        "n_final_segments": int(len(profile)),
    }
    with open(reports_dir / "phase7_8_comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Phase 7-9 complete: Selected %s (%d segments).", final_method, len(profile))
    return summary


if __name__ == "__main__":
    run_comparison_and_profiling()
