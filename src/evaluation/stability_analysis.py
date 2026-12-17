"""Phase 10: Segment Stability & Migration Analysis Across Two Time Periods.

Splits the cleaned dataset into:
- Period 1: 2024-01-01 to 2024-12-31
- Period 2: 2025-01-01 to 2025-12-31

Runs feature engineering and segmentation independently on each period, performs
Hungarian algorithm (linear_sum_assignment) centroid alignment against the full-period
canonical clusters before comparing K-Means clusters across periods, and generates:
- Segment migration matrix
- Stability summary & retention metrics
- Migration heatmap & Sankey visualization
- Drivers of district/office/service migrations
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from sklearn.preprocessing import StandardScaler

from src.features.build_features import compute_entity_features
from src.segmentation.rfm_segmentation import run_rfm_segmentation
from src.utils import ensure_directories, get_logger, load_config, resolve_path

logger = get_logger(__name__)


def _fit_aligned_kmeans_for_period(
    period_entities: pd.DataFrame,
    canonical_centroids: np.ndarray,
    canonical_names: list[str],
    selected_features: list[str],
    skewed_cols: list[str],
    seed: int,
) -> pd.DataFrame:
    """Fit independent K-Means on a period using within-period z-scaling and Hungarian alignment."""
    work = period_entities[selected_features].copy()
    for col in skewed_cols:
        if col in work.columns:
            work[col] = np.log1p(np.maximum(work[col], 0.0))
    # Standardize within the period so 12-month volume scale matches canonical z-space
    period_scaler = StandardScaler()
    X_p = period_scaler.fit_transform(work.to_numpy(dtype=np.float64))

    k = len(canonical_names)
    km = KMeans(n_clusters=k, n_init=25, max_iter=500, random_state=seed)
    raw_labels = km.fit_predict(X_p)

    # Optimal 1-to-1 centroid alignment against canonical full-period centroids in z-space
    cost_matrix = cdist(km.cluster_centers_, canonical_centroids, metric="euclidean")
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    label_to_name = {int(r): canonical_names[int(c)] for r, c in zip(row_ind, col_ind)}

    out = period_entities.copy()
    out["period_cluster_raw"] = raw_labels
    out["period_segment"] = pd.Series(raw_labels, index=out.index).map(label_to_name)
    return out


def run_stability_analysis(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run independent two-period segmentation stability and migration analysis."""
    cfg = cfg or load_config()
    ensure_directories(cfg)

    seed = int(cfg["project"]["random_seed"])
    split_dt = pd.Timestamp(cfg["segmentation"]["period_split_date"])

    cleaned_df = pd.read_parquet(resolve_path(cfg["paths"]["cleaned_data"]))
    final_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_final"]))
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    charts_dir = resolve_path(cfg["paths"]["charts_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    with open(models_dir / "kmeans_metadata.json", "r", encoding="utf-8") as f:
        km_meta = json.load(f)
    km_model = joblib.load(models_dir / "kmeans_model.joblib")

    # Canonical cluster index -> segment name order
    cluster_name_map = {int(k): v for k, v in km_meta["cluster_name_map"].items()}
    canonical_names = [cluster_name_map[i] for i in range(len(cluster_name_map))]
    canonical_centroids = km_model.cluster_centers_

    p1_raw = cleaned_df[cleaned_df["request_date"] < split_dt]
    p2_raw = cleaned_df[cleaned_df["request_date"] >= split_dt]

    p1_ref = pd.Timestamp(p1_raw["request_date"].max())
    p2_ref = pd.Timestamp(p2_raw["request_date"].max())

    logger.info("Computing Period 1 (%d rows) and Period 2 (%d rows) entity features...", len(p1_raw), len(p2_raw))
    p1_feat = compute_entity_features(p1_raw, reference_date=p1_ref)
    p2_feat = compute_entity_features(p2_raw, reference_date=p2_ref)

    # Independent RFM on both periods (for RFM vs K-Means stability comparison)
    p1_rfm = run_rfm_segmentation(p1_feat, cfg=cfg, save_outputs=False)
    p2_rfm = run_rfm_segmentation(p2_feat, cfg=cfg, save_outputs=False)
    rfm_mig = p1_rfm[["entity_id", "rfm_segment"]].merge(
        p2_rfm[["entity_id", "rfm_segment"]],
        on="entity_id",
        suffixes=("_p1", "_p2"),
    )
    rfm_retention_pct = float((rfm_mig["rfm_segment_p1"] == rfm_mig["rfm_segment_p2"]).mean() * 100)

    # Independent K-Means + Hungarian centroid alignment on both periods
    p1_km = _fit_aligned_kmeans_for_period(
        p1_feat,
        canonical_centroids,
        canonical_names,
        km_meta["selected_features"],
        km_meta["log1p_transformed_features"],
        seed,
    )
    p2_km = _fit_aligned_kmeans_for_period(
        p2_feat,
        canonical_centroids,
        canonical_names,
        km_meta["selected_features"],
        km_meta["log1p_transformed_features"],
        seed,
    )

    p1_km.to_parquet(resolve_path(cfg["paths"]["period1_final"]), index=False)
    p2_km.to_parquet(resolve_path(cfg["paths"]["period2_final"]), index=False)

    mig = p1_km[
        ["entity_id", "office_code", "district", "department", "service_type", "period_segment", "frequency", "avg_turnaround_time", "sla_breach_rate", "digital_adoption_rate"]
    ].merge(
        p2_km[
            ["entity_id", "period_segment", "frequency", "avg_turnaround_time", "sla_breach_rate", "digital_adoption_rate"]
        ],
        on="entity_id",
        suffixes=("_p1", "_p2"),
    )
    mig["retained"] = mig["period_segment_p1"] == mig["period_segment_p2"]
    mig["delta_frequency_pct"] = ((mig["frequency_p2"] - mig["frequency_p1"]) / mig["frequency_p1"].replace(0, np.nan) * 100).round(2)
    mig["delta_tat_days"] = (mig["avg_turnaround_time_p2"] - mig["avg_turnaround_time_p1"]).round(2)
    mig["delta_sla_breach_pp"] = ((mig["sla_breach_rate_p2"] - mig["sla_breach_rate_p1"]) * 100).round(2)

    mig.to_csv(tables_dir / "phase10_entity_migration_detail.csv", index=False)

    # Migration Matrix (counts & row percentages)
    mig_matrix = pd.crosstab(mig["period_segment_p1"], mig["period_segment_p2"], margins=True, margins_name="Total")
    mig_matrix.to_csv(resolve_path(cfg["paths"]["migration_matrix"]))

    mig_counts = pd.crosstab(mig["period_segment_p1"], mig["period_segment_p2"])
    mig_row_pct = mig_counts.div(mig_counts.sum(axis=1), axis=0) * 100

    # Per-segment stability summary
    seg_stab = (
        mig.groupby("period_segment_p1")
        .agg(
            p1_entities=("entity_id", "count"),
            retained_entities=("retained", "sum"),
        )
        .reset_index()
        .rename(columns={"period_segment_p1": "segment_name"})
    )
    seg_stab["migrated_out_entities"] = seg_stab["p1_entities"] - seg_stab["retained_entities"]
    seg_stab["retention_rate_pct"] = (seg_stab["retained_entities"] / seg_stab["p1_entities"] * 100).round(2)
    seg_stab["stability_classification"] = np.where(
        seg_stab["retention_rate_pct"] >= 70.0,
        "Stable",
        np.where(seg_stab["retention_rate_pct"] >= 50.0, "Moderately Dynamic", "Dynamic / Migrating"),
    )
    seg_stab = seg_stab.sort_values("retention_rate_pct", ascending=False)
    seg_stab.to_csv(tables_dir / "phase10_stability_summary.csv", index=False)

    # District & Service migration summary (explaining why entities migrated)
    dist_mig = (
        mig.groupby("district")
        .agg(
            total_units=("entity_id", "count"),
            retained_units=("retained", "sum"),
            avg_delta_tat=("delta_tat_days", "mean"),
            avg_delta_sla_pp=("delta_sla_breach_pp", "mean"),
            avg_growth_pct=("delta_frequency_pct", "mean"),
        )
        .reset_index()
    )
    dist_mig["migration_pct"] = ((1.0 - dist_mig["retained_units"] / dist_mig["total_units"]) * 100).round(2)
    dist_mig.to_csv(tables_dir / "phase10_district_migration_drivers.csv", index=False)

    # Visualization 1: Segment Migration Heatmap
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    sns.heatmap(
        mig_row_pct,
        annot=mig_counts.astype(str) + "\n(" + mig_row_pct.round(1).astype(str) + "%)",
        fmt="",
        cmap="Blues",
        ax=ax,
        cbar_kws={"label": "Transition Share (% of Period 1 Segment)"},
    )
    ax.set_title("Segment Migration Matrix: Period 1 (2024) → Period 2 (2025)")
    ax.set_xlabel("Period 2 (2025) Assigned Segment")
    ax.set_ylabel("Period 1 (2024) Assigned Segment")
    plt.xticks(rotation=22, ha="right")
    fig.tight_layout()
    fig.savefig(charts_dir / "phase10_migration_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Visualization 2: Interactive Plotly Sankey Diagram (saved as HTML for dashboard & docs)
    flows = mig.groupby(["period_segment_p1", "period_segment_p2"]).size().reset_index(name="count")
    p1_labels = sorted(mig["period_segment_p1"].unique().tolist())
    p2_labels = sorted(mig["period_segment_p2"].unique().tolist())
    all_nodes = [f"2024: {s}" for s in p1_labels] + [f"2025: {s}" for s in p2_labels]
    p1_idx = {s: i for i, s in enumerate(p1_labels)}
    p2_idx = {s: len(p1_labels) + i for i, s in enumerate(p2_labels)}

    sankey_fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(
                    pad=18,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=all_nodes,
                ),
                link=dict(
                    source=[p1_idx[s] for s in flows["period_segment_p1"]],
                    target=[p2_idx[t] for t in flows["period_segment_p2"]],
                    value=flows["count"].tolist(),
                ),
            )
        ]
    )
    sankey_fig.update_layout(title_text="Citizen Service Segment Migration Flow (2024 → 2025)", font_size=11)
    sankey_fig.write_html(charts_dir / "phase10_migration_sankey.html")

    # Static summary chart of segment retention + top transition flows
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    s_plot = seg_stab.sort_values("retention_rate_pct", ascending=True)
    axes[0].barh(s_plot["segment_name"], s_plot["retention_rate_pct"], color="#2A9D8F")
    axes[0].axvline(70, color="#CA6702", linestyle="--", label="70% Stability Threshold")
    axes[0].set_title("Segment Retention Rate (2024 → 2025)")
    axes[0].set_xlabel("Retained Entities (%)")
    for idx, r in enumerate(s_plot.itertuples()):
        axes[0].text(r.retention_rate_pct + 1.0, idx, f"{r.retention_rate_pct:.1f}% ({r.retained_entities}/{r.p1_entities})", va="center", fontsize=8.5)
    axes[0].set_xlim(0, 118)
    axes[0].legend(loc="lower right")

    changed_flows = flows[flows["period_segment_p1"] != flows["period_segment_p2"]].sort_values("count", ascending=False).head(8)
    changed_flows["flow_label"] = changed_flows["period_segment_p1"].str.replace(" Units", "") + " → " + changed_flows["period_segment_p2"].str.replace(" Units", "")
    cf_plot = changed_flows.sort_values("count", ascending=True)
    axes[1].barh(cf_plot["flow_label"], cf_plot["count"], color="#1B4965")
    axes[1].set_title("Top Cross-Segment Migration Pathways (2024 → 2025)")
    axes[1].set_xlabel("Number of Migrating Units")
    for idx, r in enumerate(cf_plot.itertuples()):
        axes[1].text(r.count + 0.4, idx, str(r.count), va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(1, cf_plot["count"].max()) * 1.18)

    fig.tight_layout()
    fig.savefig(charts_dir / "phase10_stability_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    retained_n = int(mig["retained"].sum())
    total_n = int(len(mig))
    migrated_n = total_n - retained_n
    km_retention_pct = round(retained_n / total_n * 100, 2)

    summary = {
        "total_entities_compared": total_n,
        "retained_entities": retained_n,
        "migrated_entities": migrated_n,
        "kmeans_retention_rate_pct": km_retention_pct,
        "kmeans_migration_rate_pct": round(100.0 - km_retention_pct, 2),
        "rfm_retention_rate_pct": round(rfm_retention_pct, 2),
        "most_stable_segment": str(seg_stab.iloc[0]["segment_name"]),
        "most_stable_retention_pct": float(seg_stab.iloc[0]["retention_rate_pct"]),
        "least_stable_segment": str(seg_stab.iloc[-1]["segment_name"]),
        "least_stable_retention_pct": float(seg_stab.iloc[-1]["retention_rate_pct"]),
        "highest_migration_district": str(dist_mig.sort_values("migration_pct", ascending=False).iloc[0]["district"]),
        "highest_migration_district_pct": float(dist_mig.sort_values("migration_pct", ascending=False).iloc[0]["migration_pct"]),
    }
    with open(reports_dir / "phase10_stability_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Phase 10 Stability Analysis complete: %d/%d retained (%.2f%%), %d migrated (%.2f%%).",
        retained_n,
        total_n,
        km_retention_pct,
        migrated_n,
        100.0 - km_retention_pct,
    )
    return summary


if __name__ == "__main__":
    run_stability_analysis()
