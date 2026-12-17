"""Phase 6: K-Means Behavioral Clustering Pipeline.

Steps implemented:
1. Candidate behavioral feature selection
2. Automated redundancy screening (|r| > 0.85)
3. Skewness detection & log1p transformation
4. StandardScaler standardization
5. Elbow Method & Silhouette Score evaluation across k=2..8
6. Optimal k selection respecting >= 5% minimum segment size rule
7. Final model training, PCA 2D projection, centroid-driven naming, and Joblib persistence
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.utils import ensure_directories, get_logger, load_config, resolve_path

logger = get_logger(__name__)

CANDIDATE_FEATURES: list[str] = [
    "frequency",
    "total_operational_value",
    "avg_operational_value",
    "request_growth_rate",
    "seasonal_demand_ratio",
    "avg_turnaround_time",
    "median_turnaround_time",
    "sla_breach_rate",
    "grievance_rate",
    "grievance_closure_rate",
    "pending_request_rate",
    "digital_adoption_rate",
]

# Explicit domain preference when two features are collinear (|r| > 0.85)
DROP_WHEN_COLLINEAR_WITH: dict[str, str] = {
    "total_operational_value": "frequency",
    "avg_turnaround_time": "median_turnaround_time",
}


def select_and_prepare_features(
    entity_df: pd.DataFrame,
    corr_threshold: float = 0.85,
) -> tuple[np.ndarray, list[str], list[str], StandardScaler, dict[str, Any]]:
    """Screen collinear features, transform skewed distributions, and scale."""
    corr_matrix = entity_df[CANDIDATE_FEATURES].corr().abs()
    dropped_collinear: list[dict[str, Any]] = []
    selected = list(CANDIDATE_FEATURES)

    for drop_col, keep_col in DROP_WHEN_COLLINEAR_WITH.items():
        if drop_col in selected and keep_col in selected:
            r_val = float(corr_matrix.loc[drop_col, keep_col])
            if r_val > corr_threshold:
                selected.remove(drop_col)
                dropped_collinear.append(
                    {"dropped": drop_col, "kept": keep_col, "abs_corr": round(r_val, 4)}
                )

    work = entity_df[selected].copy()
    skewed_cols: list[str] = []
    for col in selected:
        if (work[col] >= 0).all() and float(work[col].skew()) > 0.75:
            work[col] = np.log1p(work[col])
            skewed_cols.append(col)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(work.to_numpy(dtype=np.float64))

    prep_meta = {
        "candidate_features": CANDIDATE_FEATURES,
        "selected_features": selected,
        "dropped_collinear": dropped_collinear,
        "log1p_transformed_features": skewed_cols,
    }
    return X_scaled, selected, skewed_cols, scaler, prep_meta


def transform_with_existing_prep(
    entity_df: pd.DataFrame,
    selected_features: list[str],
    skewed_cols: list[str],
    scaler: StandardScaler,
) -> np.ndarray:
    """Apply identical log1p + fitted scaler transformation to another period's data."""
    work = entity_df[selected_features].copy()
    for col in skewed_cols:
        if col in work.columns:
            work[col] = np.log1p(np.maximum(work[col], 0.0))
    return scaler.transform(work.to_numpy(dtype=np.float64))


def name_kmeans_clusters(df_with_cluster: pd.DataFrame, cluster_col: str = "kmeans_cluster") -> dict[int, str]:
    """Assign deterministic, analytics-driven business names to K-Means clusters."""
    summary = (
        df_with_cluster.groupby(cluster_col)
        .agg(
            freq=("frequency", "mean"),
            growth=("request_growth_rate", "mean"),
            sla_breach=("sla_breach_rate", "mean"),
            grievance=("grievance_rate", "mean"),
            pending=("pending_request_rate", "mean"),
            tat=("median_turnaround_time", "mean"),
            digital=("digital_adoption_rate", "mean"),
        )
        .reset_index()
    )

    # Composite distress index to identify Operationally Challenged cluster first
    summary["distress"] = (
        summary["sla_breach"].rank(pct=True)
        + summary["grievance"].rank(pct=True)
        + summary["pending"].rank(pct=True)
    )
    assigned: dict[int, str] = {}
    remaining = set(summary[cluster_col].astype(int).tolist())

    # 1. Highest distress (SLA breach + grievances + pendency) -> Operationally Challenged
    challenged_id = int(summary.loc[summary["distress"].idxmax(), cluster_col])
    assigned[challenged_id] = "Operationally Challenged Units"
    remaining.remove(challenged_id)

    # 2. Highest growth & digital adoption among remaining -> Emerging Digital Growers
    rem_df = summary[summary[cluster_col].isin(remaining)]
    if not rem_df.empty:
        em_score = rem_df["growth"].rank(pct=True) + rem_df["digital"].rank(pct=True)
        em_id = int(rem_df.loc[em_score.idxmax(), cluster_col])
        assigned[em_id] = "Emerging Digital Growers"
        remaining.remove(em_id)

    # 3. Lowest frequency among remaining -> Low-Engagement Niche Units
    rem_df = summary[summary[cluster_col].isin(remaining)]
    if not rem_df.empty:
        low_id = int(rem_df.loc[rem_df["freq"].idxmin(), cluster_col])
        assigned[low_id] = "Low-Engagement Niche Units"
        remaining.remove(low_id)

    # 4. Highest frequency & lowest SLA breach among remaining -> High-Efficiency Core Units
    rem_df = summary[summary[cluster_col].isin(remaining)]
    if not rem_df.empty:
        eff_score = rem_df["freq"].rank(pct=True) - rem_df["sla_breach"].rank(pct=True)
        core_id = int(rem_df.loc[eff_score.idxmax(), cluster_col])
        assigned[core_id] = "High-Efficiency Core Units"
        remaining.remove(core_id)

    # 5. Any remaining -> Consistent Steady Performers (or numbered if >5)
    for idx, cid in enumerate(sorted(remaining)):
        assigned[cid] = "Consistent Steady Performers" if idx == 0 else f"Consistent Performers Tier {idx + 1}"

    return assigned


def run_kmeans_clustering(
    entity_df: pd.DataFrame | None = None,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Run K-Means evaluation, select optimal k, train final model, and save artifacts."""
    cfg = cfg or load_config()
    ensure_directories(cfg)

    if entity_df is None:
        entity_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_features"]))

    seed = int(cfg["project"]["random_seed"])
    k_range = list(cfg["segmentation"]["kmeans_k_range"])
    min_share_pct = float(cfg["segmentation"]["min_segment_share_pct"])

    X_scaled, selected_features, skewed_cols, scaler, prep_meta = select_and_prepare_features(entity_df)

    eval_rows: list[dict[str, Any]] = []
    models: dict[int, KMeans] = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=25, max_iter=500, random_state=seed)
        labels = km.fit_predict(X_scaled)
        models[k] = km
        counts = pd.Series(labels).value_counts()
        min_pct = float(counts.min() / len(labels) * 100)
        eval_rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(float(silhouette_score(X_scaled, labels)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
                "min_cluster_size": int(counts.min()),
                "min_cluster_pct": round(min_pct, 2),
                "meets_min_5pct_rule": bool(min_pct >= min_share_pct),
            }
        )

    eval_df = pd.DataFrame(eval_rows)
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    charts_dir = resolve_path(cfg["paths"]["charts_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    eval_df.to_csv(tables_dir / "phase6_kmeans_k_selection.csv", index=False)

    # Select optimal k: maximize silhouette among k >= 4 that satisfy >=5% size rule (or overall valid)
    valid_eval = eval_df[eval_df["meets_min_5pct_rule"] & (eval_df["k"] >= 4)]
    if valid_eval.empty:
        valid_eval = eval_df[eval_df["meets_min_5pct_rule"]]
    if valid_eval.empty:
        valid_eval = eval_df
    best_k = int(valid_eval.loc[valid_eval["silhouette_score"].idxmax(), "k"])

    final_km = models[best_k]
    df = entity_df.copy()
    df["kmeans_cluster"] = final_km.labels_.astype(int)
    cluster_name_map = name_kmeans_clusters(df, "kmeans_cluster")
    df["kmeans_segment"] = df["kmeans_cluster"].map(cluster_name_map)

    # 2D PCA projection for visualization
    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X_scaled)
    df["pca_1"] = coords[:, 0]
    df["pca_2"] = coords[:, 1]
    explained_var = [round(float(v * 100), 2) for v in pca.explained_variance_ratio_]

    # Save model & metadata
    joblib.dump(final_km, models_dir / "kmeans_model.joblib")
    joblib.dump(scaler, models_dir / "kmeans_scaler.joblib")
    joblib.dump(pca, models_dir / "pca_2d.joblib")

    kmeans_meta = {
        "optimal_k": best_k,
        "cluster_name_map": {str(k): v for k, v in cluster_name_map.items()},
        "pca_explained_variance_pct": explained_var,
        "best_silhouette": float(eval_df.loc[eval_df["k"] == best_k, "silhouette_score"].iloc[0]),
        **prep_meta,
    }
    with open(models_dir / "kmeans_metadata.json", "w", encoding="utf-8") as f:
        json.dump(kmeans_meta, f, indent=2)

    df.to_parquet(resolve_path(cfg["paths"]["entity_kmeans"]), index=False)

    # Cluster profile table
    profile = (
        df.groupby(["kmeans_cluster", "kmeans_segment"])
        .agg(
            entity_count=("entity_id", "count"),
            total_requests=("frequency", "sum"),
            avg_frequency=("frequency", "mean"),
            avg_operational_value=("total_operational_value", "mean"),
            avg_tat=("avg_turnaround_time", "mean"),
            median_tat=("median_turnaround_time", "median"),
            sla_breach_rate=("sla_breach_rate", "mean"),
            grievance_rate=("grievance_rate", "mean"),
            grievance_closure_rate=("grievance_closure_rate", "mean"),
            pending_rate=("pending_request_rate", "mean"),
            completion_rate=("service_completion_rate", "mean"),
            growth_rate=("request_growth_rate", "mean"),
            digital_adoption_rate=("digital_adoption_rate", "mean"),
        )
        .reset_index()
    )
    profile["entity_pct"] = (profile["entity_count"] / len(df) * 100).round(2)
    profile["volume_pct"] = (profile["total_requests"] / profile["total_requests"].sum() * 100).round(2)
    profile = profile.sort_values("total_requests", ascending=False)
    profile.to_csv(tables_dir / "phase6_kmeans_cluster_profile.csv", index=False)

    # Charts
    sns.set_theme(style="whitegrid")

    # 1. Elbow & Silhouette Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(eval_df["k"], eval_df["inertia"], marker="o", color="#1B4965", linewidth=2.2)
    axes[0].axvline(best_k, color="#AE2012", linestyle="--", label=f"Selected k={best_k}")
    axes[0].set_title("Elbow Method: Inertia vs. Number of Clusters (k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    axes[0].legend()

    axes[1].plot(eval_df["k"], eval_df["silhouette_score"], marker="s", color="#2A9D8F", linewidth=2.2)
    axes[1].axvline(best_k, color="#AE2012", linestyle="--", label=f"Selected k={best_k} (Sil={kmeans_meta['best_silhouette']:.3f})")
    axes[1].set_title("Silhouette Score vs. Number of Clusters (k)")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Mean Silhouette Score")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(charts_dir / "kmeans_01_elbow_silhouette.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Cluster Distribution Chart
    p_sorted = profile.sort_values("entity_count", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.barh(p_sorted["kmeans_segment"], p_sorted["entity_count"], color="#1B4965")
    ax.set_title(f"K-Means Cluster Distribution (k={best_k}, n=396 Service Delivery Units)")
    ax.set_xlabel("Number of Entities")
    for b, row in zip(bars, p_sorted.itertuples()):
        ax.text(b.get_width() + 2, b.get_y() + b.get_height() / 2, f"{row.entity_count} ({row.entity_pct:.1f}% | {row.volume_pct:.1f}% vol)", va="center", fontsize=8.5)
    ax.set_xlim(0, p_sorted["entity_count"].max() * 1.35)
    fig.tight_layout()
    fig.savefig(charts_dir / "kmeans_02_cluster_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. PCA 2D Cluster Visualization
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    palette = sns.color_palette("Set2", n_colors=best_k)
    for idx, (seg_name, grp) in enumerate(df.groupby("kmeans_segment")):
        ax.scatter(grp["pca_1"], grp["pca_2"], label=f"{seg_name} (n={len(grp)})", s=55, alpha=0.82, color=palette[idx], edgecolors="black", linewidth=0.4)
        cx, cy = grp["pca_1"].mean(), grp["pca_2"].mean()
        ax.scatter(cx, cy, marker="X", s=190, color=palette[idx], edgecolors="black", linewidth=1.2, zorder=5)
    ax.set_title(f"K-Means Clusters Projected onto 2D PCA Space (Explained Var: {sum(explained_var):.1f}%)")
    ax.set_xlabel(f"Principal Component 1 ({explained_var[0]:.1f}% variance)")
    ax.set_ylabel(f"Principal Component 2 ({explained_var[1]:.1f}% variance)")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(charts_dir / "kmeans_03_pca_2d_clusters.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    with open(reports_dir / "phase6_kmeans_summary.json", "w", encoding="utf-8") as f:
        json.dump(kmeans_meta, f, indent=2)

    logger.info("Phase 6 K-Means complete: k=%d, silhouette=%.4f", best_k, kmeans_meta["best_silhouette"])
    return df


if __name__ == "__main__":
    run_kmeans_clustering()
