"""Phase 5: RFM-Style Segmentation for Citizen Service Delivery Units.

Adapts Recency-Frequency-Value (RFM/RFV) methodology to e-governance service units:
- Recency (R): Operational recency tiers (handling zero-day tie density deterministically)
- Frequency (F): Quartile-based demand volume score (1-4)
- Value (V): Quartile-based operational service value proxy score (1-4)
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import ensure_directories, get_logger, load_config, resolve_path

logger = get_logger(__name__)


def _score_recency(recency_days: pd.Series) -> pd.Series:
    """Deterministic tie-aware 1-4 score for recency_days (4 = most recent)."""
    # Because active municipal units often receive requests on the final day (0 days),
    # pure qcut breaks ties arbitrarily. Use operational recency thresholds.
    return np.where(
        recency_days <= 0,
        4,
        np.where(recency_days <= 3, 3, np.where(recency_days <= 14, 2, 1)),
    )


def _score_quartile(series: pd.Series) -> pd.Series:
    """Deterministic quartile scoring (1 = lowest, 4 = highest) using rank tie-breaking."""
    ranked = series.rank(method="average")
    return pd.qcut(ranked, q=4, labels=[1, 2, 3, 4]).astype(int)


def _assign_rfm_segment(row: pd.Series) -> str:
    """Transparent deterministic rule-set mapping R, F, V scores to business segments."""
    r, f, v = int(row["R_score"]), int(row["F_score"]), int(row["V_score"])
    if r >= 3 and f >= 3 and v >= 3:
        return "Core High-Demand Priority"
    if r >= 3 and f >= 3 and v <= 2:
        return "High-Volume Routine Services"
    if r >= 3 and f <= 2 and v >= 3:
        return "High-Priority Selective Services"
    if r >= 3 and f == 2 and v == 2:
        return "Consistent Mid-Tier Performers"
    return "Low-Engagement / Sporadic Services"


def run_rfm_segmentation(
    entity_df: pd.DataFrame | None = None,
    cfg: dict[str, Any] | None = None,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Compute R, F, V scores and assign transparent RFM segments."""
    cfg = cfg or load_config()
    ensure_directories(cfg)

    if entity_df is None:
        entity_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_features"]))

    df = entity_df.copy()
    df["R_score"] = _score_recency(df["recency_days"])
    df["F_score"] = _score_quartile(df["frequency"])
    df["V_score"] = _score_quartile(df["total_operational_value"])
    df["RFM_score_sum"] = df["R_score"] + df["F_score"] + df["V_score"]
    df["RFM_code"] = (
        df["R_score"].astype(str) + df["F_score"].astype(str) + df["V_score"].astype(str)
    )
    df["rfm_segment"] = df.apply(_assign_rfm_segment, axis=1)

    if save_outputs:
        rfm_path = resolve_path(cfg["paths"]["entity_rfm"])
        tables_dir = resolve_path(cfg["paths"]["tables_dir"])
        charts_dir = resolve_path(cfg["paths"]["charts_dir"])
        reports_dir = resolve_path(cfg["paths"]["reports_dir"])

        df.to_parquet(rfm_path, index=False)

        profile = (
            df.groupby("rfm_segment")
            .agg(
                entity_count=("entity_id", "count"),
                total_requests=("frequency", "sum"),
                avg_frequency=("frequency", "mean"),
                avg_operational_value=("total_operational_value", "mean"),
                avg_recency_days=("recency_days", "mean"),
                avg_tat=("avg_turnaround_time", "mean"),
                median_tat=("median_turnaround_time", "median"),
                sla_breach_rate=("sla_breach_rate", "mean"),
                grievance_rate=("grievance_rate", "mean"),
                grievance_closure_rate=("grievance_closure_rate", "mean"),
                pending_rate=("pending_request_rate", "mean"),
                growth_rate=("request_growth_rate", "mean"),
            )
            .reset_index()
        )
        profile["entity_pct"] = (profile["entity_count"] / len(df) * 100).round(2)
        profile["volume_pct"] = (profile["total_requests"] / profile["total_requests"].sum() * 100).round(2)
        profile = profile.sort_values("total_requests", ascending=False)
        profile.to_csv(tables_dir / "phase5_rfm_segment_profile.csv", index=False)

        # Visualization: RFM Segment Distribution & Operational KPIs
        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        p_sorted = profile.sort_values("entity_count", ascending=True)
        axes[0].barh(p_sorted["rfm_segment"], p_sorted["entity_count"], color="#1B4965")
        axes[0].set_title("RFM Segments: Entity Count (n=396 Units)")
        axes[0].set_xlabel("Number of Service Delivery Units")
        for idx, row in enumerate(p_sorted.itertuples()):
            axes[0].text(row.entity_count + 2, idx, f"{row.entity_count} ({row.entity_pct:.1f}%)", va="center", fontsize=8.5)
        axes[0].set_xlim(0, p_sorted["entity_count"].max() * 1.25)

        axes[1].barh(p_sorted["rfm_segment"], p_sorted["sla_breach_rate"] * 100, color="#CA6702")
        axes[1].set_title("RFM Segments: Mean SLA Breach Rate (%)")
        axes[1].set_xlabel("SLA Breach Rate (%)")
        for idx, row in enumerate(p_sorted.itertuples()):
            axes[1].text(row.sla_breach_rate * 100 + 0.6, idx, f"{row.sla_breach_rate * 100:.1f}%", va="center", fontsize=8.5)
        axes[1].set_xlim(0, (p_sorted["sla_breach_rate"] * 100).max() * 1.22)

        fig.tight_layout()
        fig.savefig(charts_dir / "rfm_01_segment_overview.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        with open(reports_dir / "phase5_rfm_summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_segments": int(profile.shape[0]),
                    "min_segment_pct": float(profile["entity_pct"].min()),
                    "segments": profile[["rfm_segment", "entity_count", "entity_pct", "volume_pct"]].to_dict(orient="records"),
                },
                f,
                indent=2,
            )
        logger.info("Phase 5 RFM Segmentation complete (%d segments).", len(profile))

    return df


if __name__ == "__main__":
    run_rfm_segmentation()
