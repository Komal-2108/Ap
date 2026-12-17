"""Phase 11: Interactive E-Governance Analytics Dashboard (Streamlit + Plotly).

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "outputs" / "tables"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "outputs" / "reports"
CHARTS_DIR = ROOT / "outputs" / "charts"
MODELS_DIR = ROOT / "models"

st.set_page_config(
    page_title="Delhi Municipal Corporation | Citizen Service Segmentation",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1B4965;
        border-radius: 8px;
        padding: 12px 14px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        flex-wrap: wrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dashboard_data() -> dict[str, object]:
    entity_final = pd.read_parquet(PROCESSED_DIR / "entity_final_segments.parquet")
    p1_df = pd.read_parquet(PROCESSED_DIR / "period1_segments.parquet")
    p2_df = pd.read_parquet(PROCESSED_DIR / "period2_segments.parquet")
    monthly_agg = pd.read_parquet(TABLES_DIR / "dashboard_monthly_agg.parquet")

    rfm_profile = pd.read_csv(TABLES_DIR / "phase5_rfm_segment_profile.csv")
    k_eval = pd.read_csv(TABLES_DIR / "phase6_kmeans_k_selection.csv")
    model_comp = pd.read_csv(TABLES_DIR / "phase7_model_comparison.csv")
    final_profile = pd.read_csv(TABLES_DIR / "phase8_final_segment_profile.csv")
    recs = pd.read_csv(TABLES_DIR / "phase9_business_recommendations.csv")
    mig_detail = pd.read_csv(TABLES_DIR / "phase10_entity_migration_detail.csv")
    mig_matrix = pd.read_csv(TABLES_DIR / "segment_migration_matrix.csv", index_col=0)
    stab_summary = pd.read_csv(TABLES_DIR / "phase10_stability_summary.csv")
    dist_mig = pd.read_csv(TABLES_DIR / "phase10_district_migration_drivers.csv")
    qa_comp = pd.read_csv(TABLES_DIR / "phase2_before_after_quality.csv")

    with open(MODELS_DIR / "kmeans_metadata.json", "r", encoding="utf-8") as f:
        km_meta = json.load(f)
    with open(REPORTS_DIR / "phase4_eda_observations.json", "r", encoding="utf-8") as f:
        eda_obs = json.load(f)
    with open(REPORTS_DIR / "phase10_stability_summary.json", "r", encoding="utf-8") as f:
        stab_obs = json.load(f)

    return {
        "entity_final": entity_final,
        "p1": p1_df,
        "p2": p2_df,
        "monthly": monthly_agg,
        "rfm_profile": rfm_profile,
        "k_eval": k_eval,
        "model_comp": model_comp,
        "final_profile": final_profile,
        "recs": recs,
        "mig_detail": mig_detail,
        "mig_matrix": mig_matrix,
        "stab_summary": stab_summary,
        "dist_mig": dist_mig,
        "qa_comp": qa_comp,
        "km_meta": km_meta,
        "eda_obs": eda_obs,
        "stab_obs": stab_obs,
    }


def main() -> None:
    data = load_dashboard_data()
    entity_all: pd.DataFrame = data["entity_final"]  # type: ignore[assignment]
    p1_df: pd.DataFrame = data["p1"]  # type: ignore[assignment]
    p2_df: pd.DataFrame = data["p2"]  # type: ignore[assignment]
    monthly_df: pd.DataFrame = data["monthly"]  # type: ignore[assignment]

    st.title("Citizen Service Segmentation Study")
    st.caption("Delhi Municipal Corporation IT Cell (Synthetic Analytical Case Study) | E-Governance Analytics & ML Dashboard")

    # Sidebar Filters
    st.sidebar.header("Analytical Filters")
    period_choice = st.sidebar.selectbox(
        "Time Period",
        ["All (2024–2025)", "Period 1 (2024)", "Period 2 (2025)"],
        index=0,
    )

    if period_choice == "Period 1 (2024)":
        active_entities = p1_df.copy()
        active_entities["final_segment"] = active_entities["period_segment"]
        active_monthly = monthly_df[monthly_df["year_month"].str.startswith("2024")].copy()
    elif period_choice == "Period 2 (2025)":
        active_entities = p2_df.copy()
        active_entities["final_segment"] = active_entities["period_segment"]
        active_monthly = monthly_df[monthly_df["year_month"].str.startswith("2025")].copy()
    else:
        active_entities = entity_all.copy()
        active_monthly = monthly_df.copy()

    all_districts = sorted(active_entities["district"].unique().tolist())
    all_depts = sorted(active_entities["department"].unique().tolist())
    all_services = sorted(active_entities["service_type"].unique().tolist())
    all_offices = sorted(active_entities["office_code"].unique().tolist())
    all_segments = sorted(active_entities["final_segment"].unique().tolist())

    sel_districts = st.sidebar.multiselect("District", all_districts, default=all_districts)
    sel_depts = st.sidebar.multiselect("Department", all_depts, default=all_depts)
    sel_services = st.sidebar.multiselect("Service Type", all_services, default=all_services)
    sel_offices = st.sidebar.multiselect("Office Code", all_offices, default=all_offices)
    sel_segments = st.sidebar.multiselect("Segment", all_segments, default=all_segments)

    filt = active_entities[
        active_entities["district"].isin(sel_districts)
        & active_entities["department"].isin(sel_depts)
        & active_entities["service_type"].isin(sel_services)
        & active_entities["office_code"].isin(sel_offices)
        & active_entities["final_segment"].isin(sel_segments)
    ].copy()

    m_filt = active_monthly[
        active_monthly["district"].isin(sel_districts)
        & active_monthly["department"].isin(sel_depts)
        & active_monthly["service_type"].isin(sel_services)
    ].copy()

    if filt.empty:
        st.warning("No service delivery units match the current filter selection. Please broaden your filters.")
        return

    # KPI Cards
    tot_req = int(filt["frequency"].sum())
    tot_closed = int(filt["closed_count"].sum())
    tot_pending = int(filt["pending_count"].sum())
    avg_tat = float((filt["avg_turnaround_time"] * filt["closed_count"]).sum() / max(1, tot_closed))
    sla_breach_pct = float(filt["sla_breach_count"].sum() / max(1, tot_req) * 100)
    griev_tot = int(filt["grievance_count"].sum())
    griev_close_pct = float(filt["grievance_closed_count"].sum() / max(1, griev_tot) * 100)
    n_segs = int(filt["final_segment"].nunique())

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("Total Requests", f"{tot_req:,}")
    c2.metric("Completed", f"{tot_closed:,}", f"{tot_closed / max(1, tot_req) * 100:.1f}%")
    c3.metric("Pending / Open", f"{tot_pending:,}", f"{tot_pending / max(1, tot_req) * 100:.1f}%")
    c4.metric("Avg TAT", f"{avg_tat:.1f} d")
    c5.metric("SLA Breach Rate", f"{sla_breach_pct:.1f}%")
    c6.metric("Grievance Closure", f"{griev_close_pct:.1f}%")
    c7.metric("Active Segments", f"{n_segs}")

    # 12 Navigation Sections
    section_names = [
        "1. Executive Overview",
        "2. Service Demand Analysis",
        "3. District Performance",
        "4. Department Performance",
        "5. Office Performance",
        "6. Turnaround Time Analysis",
        "7. SLA & Grievance Analysis",
        "8. RFM Segmentation",
        "9. K-Means Clustering",
        "10. Segment Profiles",
        "11. Segment Migration",
        "12. Business Recommendations",
    ]
    tabs = st.tabs(section_names)

    # 1. Executive Overview
    with tabs[0]:
        st.subheader("Executive Overview")
        st.info(
            "Note: Dataset is a reproducible synthetic simulation of 800,000 raw citizen service requests "
            "(787,055 validated records across 396 Office × Service Delivery Units, 2024–2025)."
        )
        col_a, col_b = st.columns(2)
        seg_vol = filt.groupby("final_segment", as_index=False).agg(
            entities=("entity_id", "count"),
            requests=("frequency", "sum"),
            sla_breach=("sla_breach_rate", "mean"),
        )
        fig_pie = px.pie(
            seg_vol, values="requests", names="final_segment",
            title="Request Volume Share by Behavioral Segment", hole=0.42,
        )
        col_a.plotly_chart(fig_pie, use_container_width=True)

        trend_df = m_filt.groupby("year_month", as_index=False).agg(requests=("requests", "sum"), sla_breaches=("sla_breaches", "sum"))
        trend_df["sla_breach_pct"] = trend_df["sla_breaches"] / trend_df["requests"].replace(0, 1) * 100
        fig_tr = px.line(trend_df, x="year_month", y="requests", markers=True, title="Monthly Citizen Service Demand Trend")
        col_b.plotly_chart(fig_tr, use_container_width=True)

        st.markdown("#### Data Cleaning Impact Summary")
        st.dataframe(data["qa_comp"], use_container_width=True, hide_index=True)

    # 2. Service Demand Analysis
    with tabs[1]:
        st.subheader("Service Demand & Seasonality Analysis")
        svc_agg = filt.groupby("service_type", as_index=False).agg(
            requests=("frequency", "sum"),
            avg_tat=("avg_turnaround_time", "mean"),
            sla_breach_pct=("sla_breach_rate", lambda s: float(s.mean() * 100)),
            digital_pct=("digital_adoption_rate", lambda s: float(s.mean() * 100)),
        ).sort_values("requests", ascending=True)
        fig_svc = px.bar(svc_agg, x="requests", y="service_type", orientation="h", color="sla_breach_pct",
                         color_continuous_scale="RdYlGn_r", title="Service Volume Colored by Mean SLA Breach Rate (%)")
        st.plotly_chart(fig_svc, use_container_width=True)

        m_svc = m_filt.groupby(["year_month", "service_type"], as_index=False)["requests"].sum()
        fig_ms = px.line(m_svc, x="year_month", y="requests", color="service_type", title="Monthly Demand Trajectory by Service Type")
        st.plotly_chart(fig_ms, use_container_width=True)

    # 3. District Performance
    with tabs[2]:
        st.subheader("District-Wise Performance")
        dist_agg = filt.groupby("district", as_index=False).agg(
            requests=("frequency", "sum"),
            avg_tat=("avg_turnaround_time", "mean"),
            sla_breach_pct=("sla_breach_rate", lambda s: float(s.mean() * 100)),
            grievance_pct=("grievance_rate", lambda s: float(s.mean() * 100)),
            pending_pct=("pending_request_rate", lambda s: float(s.mean() * 100)),
        ).sort_values("requests", ascending=False)
        c1d, c2d = st.columns(2)
        c1d.plotly_chart(px.bar(dist_agg, x="district", y="requests", color="sla_breach_pct", color_continuous_scale="RdYlGn_r", title="District Request Volume vs. SLA Breach (%)"), use_container_width=True)
        c2d.plotly_chart(px.scatter(dist_agg, x="avg_tat", y="sla_breach_pct", size="requests", color="district", title="District Avg TAT vs. SLA Breach Rate"), use_container_width=True)
        st.dataframe(dist_agg.round(2), use_container_width=True, hide_index=True)

    # 4. Department Performance
    with tabs[3]:
        st.subheader("Department Performance Breakdown")
        dept_agg = filt.groupby("department", as_index=False).agg(
            requests=("frequency", "sum"),
            completion_pct=("service_completion_rate", lambda s: float(s.mean() * 100)),
            avg_tat=("avg_turnaround_time", "mean"),
            sla_breach_pct=("sla_breach_rate", lambda s: float(s.mean() * 100)),
            grievance_closure_pct=("grievance_closure_rate", lambda s: float(s.mean() * 100)),
        )
        st.plotly_chart(px.bar(dept_agg, x="department", y=["completion_pct", "sla_breach_pct", "grievance_closure_pct"], barmode="group", title="Department Operational KPIs (%)"), use_container_width=True)
        st.dataframe(dept_agg.round(2), use_container_width=True, hide_index=True)

    # 5. Office Performance
    with tabs[4]:
        st.subheader("Zonal Office Performance (33 Harmonized Offices)")
        off_agg = filt.groupby(["office_code", "district"], as_index=False).agg(
            requests=("frequency", "sum"),
            avg_tat=("avg_turnaround_time", "mean"),
            median_tat=("median_turnaround_time", "median"),
            sla_breach_pct=("sla_breach_rate", lambda s: float(s.mean() * 100)),
            pending_pct=("pending_request_rate", lambda s: float(s.mean() * 100)),
        ).sort_values("avg_tat", ascending=False)
        st.plotly_chart(px.bar(off_agg, x="office_code", y="avg_tat", color="sla_breach_pct", color_continuous_scale="RdYlGn_r", hover_data=["district", "requests"], title="Office-Wise Average Turnaround Time (Days)"), use_container_width=True)
        st.dataframe(off_agg.round(2), use_container_width=True, hide_index=True)

    # 6. Turnaround Time Analysis
    with tabs[5]:
        st.subheader("Turnaround Time Distribution & Skewness")
        c1t, c2t = st.columns(2)
        c1t.plotly_chart(px.histogram(filt, x="median_turnaround_time", nbins=25, color="final_segment", title="Entity Median Turnaround Time Distribution"), use_container_width=True)
        c2t.plotly_chart(px.box(filt, x="final_segment", y="avg_turnaround_time", color="final_segment", title="Turnaround Time Spread Across Segments"), use_container_width=True)

    # 7. SLA & Grievance Analysis
    with tabs[6]:
        st.subheader("SLA Breach & Grievance Resolution Analysis")
        fig_sg = px.scatter(
            filt, x="sla_breach_rate", y="grievance_rate", size="frequency",
            color="final_segment", hover_data=["entity_id", "district", "grievance_closure_rate"],
            title="Entity-Level SLA Breach Rate vs. Grievance Escalation Rate",
        )
        st.plotly_chart(fig_sg, use_container_width=True)

    # 8. RFM Segmentation
    with tabs[7]:
        st.subheader("Phase 5: RFM-Style Segmentation")
        rfm_prof = data["rfm_profile"]
        st.dataframe(rfm_prof, use_container_width=True, hide_index=True)
        if "RFM_score_sum" in entity_all.columns:
            rfm_f = entity_all[entity_all["entity_id"].isin(filt["entity_id"])]
            st.plotly_chart(px.bar(rfm_prof, x="rfm_segment", y="total_requests", color="sla_breach_rate", color_continuous_scale="RdYlGn_r", title="RFM Segment Request Volume vs. SLA Breach Rate"), use_container_width=True)

    # 9. K-Means Clustering
    with tabs[8]:
        st.subheader("Phase 6: K-Means Clustering & Model Selection")
        k_eval = data["k_eval"]
        km_meta = data["km_meta"]
        ck1, ck2 = st.columns(2)
        ck1.plotly_chart(px.line(k_eval, x="k", y="inertia", markers=True, title="Elbow Curve (Inertia vs. k)"), use_container_width=True)
        ck2.plotly_chart(px.line(k_eval, x="k", y="silhouette_score", markers=True, title=f"Silhouette Score vs. k (Selected k={km_meta['optimal_k']})"), use_container_width=True)
        if "pca_1" in filt.columns and "pca_2" in filt.columns:
            st.plotly_chart(
                px.scatter(filt, x="pca_1", y="pca_2", color="final_segment", size="frequency",
                           hover_data=["entity_id", "sla_breach_rate", "median_turnaround_time"],
                           title=f"2D PCA Cluster Projection (Explained Variance: {sum(km_meta['pca_explained_variance_pct']):.1f}%)"),
                use_container_width=True,
            )
        st.markdown("#### RFM vs. K-Means Model Comparison")
        st.dataframe(data["model_comp"], use_container_width=True, hide_index=True)

    # 10. Segment Profiles
    with tabs[9]:
        st.subheader("Phase 8: Final Segment Profiles")
        st.dataframe(data["final_profile"], use_container_width=True, hide_index=True)
        img_fp = CHARTS_DIR / "seg_02_segment_fingerprint_heatmap.png"
        if img_fp.exists():
            st.image(str(img_fp), caption="Normalized Segment Behavioral Fingerprint", use_container_width=True)

    # 11. Segment Migration
    with tabs[10]:
        st.subheader("Phase 10: Two-Period Stability & Migration Analysis (2024 → 2025)")
        stab_obs = data["stab_obs"]
        ms1, ms2, ms3, ms4 = st.columns(4)
        ms1.metric("Entities Retained", f"{stab_obs['retained_entities']} / {stab_obs['total_entities_compared']}")
        ms2.metric("K-Means Retention Rate", f"{stab_obs['kmeans_retention_rate_pct']:.1f}%")
        ms3.metric("Migration Rate", f"{stab_obs['kmeans_migration_rate_pct']:.1f}%")
        ms4.metric("RFM Retention Rate", f"{stab_obs['rfm_retention_rate_pct']:.1f}%")

        sankey_html = CHARTS_DIR / "phase10_migration_sankey.html"
        if sankey_html.exists():
            with open(sankey_html, "r", encoding="utf-8") as f:
                components.html(f.read(), height=520, scrolling=True)

        cm1, cm2 = st.columns(2)
        cm1.markdown("##### Stability Summary by Segment")
        cm1.dataframe(data["stab_summary"], use_container_width=True, hide_index=True)
        cm2.markdown("##### District Migration Drivers")
        cm2.dataframe(data["dist_mig"].round(2), use_container_width=True, hide_index=True)

        st.markdown("##### Segment Migration Matrix (2024 Rows × 2025 Columns)")
        st.dataframe(data["mig_matrix"], use_container_width=True)

    # 12. Business Recommendations
    with tabs[11]:
        st.subheader("Phase 9: Actionable Business Recommendations by Segment")
        recs_df = data["recs"]
        for row in recs_df.itertuples():
            with st.expander(f"{row.segment_id} | {row.segment_name} — {row.recommended_action}", expanded=True):
                st.markdown(f"**Observed Problem:** {row.existing_problem}")
                st.markdown(f"**Implementation Strategy:** {row.implementation_strategy}")
                st.markdown(f"**Measurable KPI:** `{row.measurable_kpi}` | **Target:** {row.target_improvement}")
                st.markdown(f"**Estimated Cost Band:** {row.estimated_implementation_cost} | **Timeline:** {row.suggested_timeline}")


if __name__ == "__main__":
    main()
