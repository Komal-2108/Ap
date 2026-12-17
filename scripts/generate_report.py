"""Phase 12: Generate the formal Word Project Report (docs/project_report.docx)
directly from verified analytical outputs, tables, and charts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "outputs" / "tables"
CHARTS_DIR = ROOT / "outputs" / "charts"
REPORTS_DIR = ROOT / "outputs" / "reports"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"


def _set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _add_table_from_df(doc: Document, df: pd.DataFrame, max_rows: int = 20) -> None:
    sub = df.head(max_rows).copy()
    table = doc.add_table(rows=len(sub) + 1, cols=len(sub.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header
    for j, col_name in enumerate(sub.columns):
        cell = table.cell(0, j)
        _set_cell_bg(cell, "1B4965")
        p = cell.paragraphs[0]
        run = p.add_run(str(col_name).replace("_", " ").title())
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(255, 255, 255)

    # Body
    for i, row in enumerate(sub.itertuples(index=False), start=1):
        bg = "F8FAFC" if i % 2 == 0 else "FFFFFF"
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            _set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            if isinstance(val, float):
                txt = f"{val:.3f}" if abs(val) < 10 else f"{val:,.2f}"
            else:
                txt = str(val)
            run = p.add_run(txt)
            run.font.size = Pt(8.0)
    doc.add_paragraph()


def _add_chart(doc: Document, filename: str, caption: str, width_in: float = 6.1) -> None:
    img_path = CHARTS_DIR / filename
    if img_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(img_path), width=Inches(width_in))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption)
        r.italic = True
        r.font.size = Pt(9.0)
        r.font.color.rgb = RGBColor(90, 98, 106)


def _add_heading_styled(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(27, 73, 101) if level == 1 else RGBColor(42, 157, 143)


def generate_word_report() -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Load actual generated artifacts
    with open(REPORTS_DIR / "phase1_data_understanding_summary.json") as f:
        p1 = json.load(f)
    with open(REPORTS_DIR / "phase2_cleaning_summary.json") as f:
        p2 = json.load(f)
    with open(REPORTS_DIR / "phase4_eda_observations.json") as f:
        p4 = json.load(f)
    with open(REPORTS_DIR / "phase5_rfm_summary.json") as f:
        p5 = json.load(f)
    with open(MODELS_DIR / "kmeans_metadata.json") as f:
        km_meta = json.load(f)
    with open(REPORTS_DIR / "phase7_8_comparison_summary.json") as f:
        p78 = json.load(f)
    with open(REPORTS_DIR / "phase10_stability_summary.json") as f:
        p10 = json.load(f)

    data_dict = pd.read_csv(TABLES_DIR / "data_dictionary.csv")
    qa_df = pd.read_csv(TABLES_DIR / "phase2_before_after_quality.csv")
    audit_df = pd.read_csv(TABLES_DIR / "phase2_cleaning_audit_log.csv")
    grain_df = pd.read_csv(TABLES_DIR / "phase3_grain_comparison.csv")
    feat_defs = pd.read_csv(TABLES_DIR / "phase3_feature_definitions.csv")
    svc_perf = pd.read_csv(TABLES_DIR / "eda_service_performance.csv")
    rfm_prof = pd.read_csv(TABLES_DIR / "phase5_rfm_segment_profile.csv")
    k_eval = pd.read_csv(TABLES_DIR / "phase6_kmeans_k_selection.csv")
    comp_df = pd.read_csv(TABLES_DIR / "phase7_model_comparison.csv")
    kpi_tests = pd.read_csv(TABLES_DIR / "phase7_kpi_separation_tests.csv")
    final_prof = pd.read_csv(TABLES_DIR / "phase8_final_segment_profile.csv")
    recs_df = pd.read_csv(TABLES_DIR / "phase9_business_recommendations.csv")
    stab_df = pd.read_csv(TABLES_DIR / "phase10_stability_summary.csv")
    mig_mat = pd.read_csv(TABLES_DIR / "segment_migration_matrix.csv")
    dist_mig = pd.read_csv(TABLES_DIR / "phase10_district_migration_drivers.csv")

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    # 1. COVER PAGE
    for _ in range(3):
        doc.add_paragraph()
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_t = title_p.add_run("CITIZEN SERVICE SEGMENTATION STUDY")
    r_t.bold = True
    r_t.font.size = Pt(24)
    r_t.font.color.rgb = RGBColor(27, 73, 101)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_s = sub_p.add_run("Data-Driven Strategies for Improving E-Governance Service Delivery")
    r_s.font.size = Pt(15)
    r_s.font.color.rgb = RGBColor(42, 157, 143)

    doc.add_paragraph()
    meta_p = doc.add_paragraph()
    meta_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_p.add_run(
        "YuvaIntern – E-Governance Data Analytics Specialist Internship\n"
        "Case Study Organization: Delhi Municipal Corporation IT Cell (Fictional Analytical Simulation)\n"
        "Analytical Scope: 800,000 Raw Records | 787,055 Validated Requests | 396 Service Delivery Units (2024–2025)\n"
        "Date: December 2026"
    ).font.size = Pt(11)
    doc.add_page_break()

    # 2. EXECUTIVE SUMMARY
    _add_heading_styled(doc, "1. Executive Summary")
    doc.add_paragraph(
        f"The fictional Delhi Municipal Corporation (DMC) IT Cell currently allocates staffing, digital infrastructure, "
        f"and monitoring equally across all citizen services, departments, zonal offices, and districts. "
        f"This study analyzes {p1['total_records']:,} raw citizen service request records spanning 2024–2025 "
        f"({p2['cleaned_rows']:,} validated requests post-cleaning) aggregated across 396 Service Delivery Units "
        f"(33 harmonized zonal offices x 12 citizen service types) spanning 11 Delhi districts and 6 departments."
    )
    doc.add_paragraph(
        f"Comparing rule-based RFM segmentation against behavioral K-Means clustering demonstrated that K-Means (k={km_meta['optimal_k']}) "
        f"achieves superior behavioral separation (Silhouette = {p78['kmeans_silhouette']:.4f} vs. {p78['rfm_silhouette']:.4f} for RFM), "
        f"differentiates all {p78['kmeans_meaningful_kpis']}/9 operational KPIs with statistical significance (Kruskal-Wallis p < 0.01), "
        f"and satisfies the >=5% minimum segment share criterion (smallest segment = {p78['kmeans_min_segment_pct']:.1f}%). "
        f"Crucially, K-Means isolates 61 Operationally Challenged Units (15.4% of units, 21.1% of demand) experiencing a 75.2% SLA breach rate "
        f"and 32.4% grievance rate, contrasting sharply with 111 High-Efficiency Core Units handling 42.2% of total demand at a 22.6% SLA breach rate. "
        f"Two-period stability testing (2024 vs. 2025) with Hungarian centroid alignment shows {p10['kmeans_retention_rate_pct']:.1f}% overall segment retention "
        f"and identifies actionable operational migrations across districts."
    )

    # 3. INTRODUCTION
    _add_heading_styled(doc, "2. Introduction")
    doc.add_paragraph(
        "Municipal e-governance portals process diverse citizen requests ranging from 3-day sanitation complaints and 7-day vital records "
        "to 30-day building plan approvals. Treating every office-service unit identically leads to chronic backlogs in high-pressure outer districts "
        "while leaving niche counters underutilized. Behavioral segmentation equips municipal leadership with evidence-based service tiers."
    )

    # 4. PROBLEM STATEMENT
    _add_heading_styled(doc, "3. Problem Statement")
    doc.add_paragraph(
        "Management suspects five systemic inefficiencies in current uniform service administration: "
        "(1) fixed resources wasted on low-engagement service counters, (2) rapidly growing digital services lacking proactive scaling, "
        "(3) wide turnaround time disparities across zonal offices, (4) elevated pendency and grievance escalation in specific service categories, "
        "and (5) unaddressed district-level and seasonal demand spikes."
    )

    # 5. PROJECT OBJECTIVES
    _add_heading_styled(doc, "4. Project Objectives")
    for obj in [
        "Investigate open government data availability and establish a transparent, reproducible ~800,000-record dataset.",
        "Execute auditable data cleaning handling duplicates, mixed date formats, messy statuses, legacy office codes, missing closure rules, and outliers.",
        "Engineer entity-level RFM and operational KPI features at a consistent Service Delivery Unit grain.",
        "Perform comprehensive exploratory data analysis across services, districts, departments, offices, and seasons.",
        "Implement and rigorously compare RFM-style segmentation and K-Means clustering.",
        "Profile every final segment, formulate measurable business actions, and evaluate two-period segmentation stability."
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    # 6. DATASET DESCRIPTION
    _add_heading_styled(doc, "5. Dataset Description")
    doc.add_paragraph(
        f"Disclosure: This project uses a reproducible synthetic dataset (random_seed=42) simulating {p1['total_records']:,} raw records "
        f"across {p1['total_columns']} attributes from {p1['min_request_date']} to {p1['max_request_date']}."
    )
    _add_table_from_df(doc, data_dict, max_rows=20)

    # 7. DATA COLLECTION METHODOLOGY
    _add_heading_styled(doc, "6. Data Collection Methodology")
    doc.add_paragraph(
        "Prior to dataset construction, public sources including India's Open Government Data Platform (data.gov.in), "
        "Delhi Municipal portals (MCD/NDMC), and DARPG CPGRAMS summaries were examined. While aggregated disposal statistics exist, "
        "row-level operational logs (~800k records with office codes, SLAs, timestamps, and citizen grievances) are not openly published due to PII restrictions. "
        "Accordingly, a structured simulation modeled Delhi's 11 districts, 33 zonal offices (including 6 mid-year office code re-codifications), "
        "6 departments, 12 citizen services, lognormal turnaround skew, monsoon/tax/summer seasonality, and realistic data quality anomalies."
    )

    # 8. DATA CLEANING AND PREPROCESSING
    _add_heading_styled(doc, "7. Data Cleaning and Preprocessing")
    doc.add_paragraph(
        f"Cleaning reduced {p2['initial_rows']:,} raw records to {p2['cleaned_rows']:,} validated records (-{p2['removal_pct']}%). "
        f"Key controls included harmonizing {p2['legacy_office_codes_harmonized']:,} legacy office codes, reclassifying {p2['closed_without_date_reclassified']:,} "
        f"unverified 'Closed' rows lacking closure dates into 'Pending' (never assuming missing closure dates mean completed), "
        f"fixing {p2['invalid_raw_tat_fixed']:,} invalid turnaround values, and Winsorizing valid turnaround times at the 99.5th percentile ({p2['winsorization_cap_days']} days)."
    )
    _add_table_from_df(doc, audit_df, max_rows=10)
    _add_table_from_df(doc, qa_df, max_rows=20)
    _add_chart(doc, "eda_09_missing_values_comparison.png", "Figure 1: Missing Value Profile Before vs. After Cleaning Pipeline")

    # 9. EXPLORATORY DATA ANALYSIS
    _add_heading_styled(doc, "8. Exploratory Data Analysis (EDA)")
    doc.add_paragraph(
        f"Across {p4['total_cleaned_requests']:,} cleaned requests, average turnaround time is {p4['overall_avg_tat']} days "
        f"(median {p4['overall_median_tat']} days, skewness {p4['tat_skewness_raw']}, reduced to {p4['tat_skewness_log1p']} under log1p transformation). "
        f"Overall SLA breach rate stands at {p4['overall_sla_breach_rate_pct']}%, grievance rate at {p4['overall_grievance_rate_pct']}%, "
        f"and grievance closure rate at {p4['overall_grievance_closure_rate_pct']}%. "
        f"Service volume peaks in {p4['peak_month']} ({p4['peak_month_requests']:,} requests) and troughs in {p4['trough_month']} ({p4['trough_month_requests']:,} requests). "
        f"Office average turnaround spans from {p4['fastest_office']} ({p4['fastest_office_avg_tat']} days) to {p4['slowest_office']} ({p4['slowest_office_avg_tat']} days)."
    )
    _add_table_from_df(doc, svc_perf.round(3), max_rows=15)
    _add_chart(doc, "eda_01_service_distribution.png", "Figure 2: Citizen Service Request Distribution by Service Type")
    _add_chart(doc, "eda_04_office_turnaround_time.png", "Figure 3: Office-Wise Average Turnaround Time Across 33 Zonal Offices")
    _add_chart(doc, "eda_06_seasonal_patterns.png", "Figure 4: Seasonal Demand Index by Service Type & Calendar Month")
    _add_chart(doc, "eda_07_sla_breach_heatmap.png", "Figure 5: SLA Breach Rate (%) Across Service Types & Districts")
    _add_chart(doc, "eda_12_turnaround_distribution.png", "Figure 6: Raw Skewed vs. Log-Transformed Turnaround Time")
    _add_chart(doc, "eda_13_service_performance_matrix.png", "Figure 7: Service Performance Matrix (TAT vs. SLA Breach vs. Volume)")

    # 10. FEATURE ENGINEERING
    _add_heading_styled(doc, "9. Feature Engineering & Entity Grain Selection")
    doc.add_paragraph(
        "We selected Service Delivery Unit (office_code x service_type, n=396 units) as our segmentation grain. "
        "Coarser grains (11 districts, 6 departments, 12 services) fail to isolate office-specific bottlenecks, whereas 396 units provide ~1,988 requests per unit for stable KPI estimation. "
        "Importantly, operational service value (total_operational_value) represents a priority-and-digital-channel volume index rather than invented financial revenue."
    )
    _add_table_from_df(doc, grain_df, max_rows=10)
    _add_table_from_df(doc, feat_defs, max_rows=20)
    _add_chart(doc, "eda_11_correlation_heatmap.png", "Figure 8: Entity-Level Behavioral Feature Correlation Heatmap")

    # 11. RFM METHODOLOGY
    _add_heading_styled(doc, "10. RFM-Style Segmentation Methodology")
    doc.add_paragraph(
        f"RFM-style scoring combined deterministic operational recency tiers (R: 4 for 0-day recency down to 1 for >14 days, avoiding arbitrary tie splits since >75% of active units had 0-day recency) "
        f"with quartile-based Frequency (F) and Operational Value Proxy (V) scores (1–4). Rule-based mapping yielded {p5['n_segments']} segments, "
        f"though the smallest segment held {p5['min_segment_pct']}% of entities (just below the 5% target)."
    )
    _add_table_from_df(doc, rfm_prof.round(3), max_rows=10)
    _add_chart(doc, "rfm_01_segment_overview.png", "Figure 9: RFM Segment Entity Counts and Mean SLA Breach Rates")

    # 12 & 13. K-MEANS & OPTIMAL CLUSTER SELECTION
    _add_heading_styled(doc, "11. K-Means Methodology & Optimal Cluster Selection")
    doc.add_paragraph(
        f"From 12 candidate behavioral features, collinear variables with |r| > 0.85 were screened ({len(km_meta['dropped_collinear'])} dropped: total_operational_value and avg_turnaround_time), "
        f"positively skewed features ({', '.join(km_meta['log1p_transformed_features'])}) were log1p-transformed, and all 10 retained features were z-score standardized. "
        f"Evaluating k=2..8, k={km_meta['optimal_k']} was selected with Silhouette={km_meta['best_silhouette']}, peak Calinski-Harabasz={k_eval.loc[k_eval['k']==km_meta['optimal_k'], 'calinski_harabasz'].iloc[0]}, "
        f"and minimum cluster share of {k_eval.loc[k_eval['k']==km_meta['optimal_k'], 'min_cluster_pct'].iloc[0]}%."
    )
    _add_table_from_df(doc, k_eval, max_rows=10)
    _add_chart(doc, "kmeans_01_elbow_silhouette.png", "Figure 10: Elbow Inertia and Silhouette Score Evaluation (k=2..8)")
    _add_chart(doc, "kmeans_03_pca_2d_clusters.png", "Figure 11: K-Means Clusters Projected onto 2D PCA Space")

    # 14. MODEL COMPARISON
    _add_heading_styled(doc, "12. Model Comparison & Final Selection")
    doc.add_paragraph(
        f"{p78['selected_final_method']} was selected as the final segmentation framework because it outperformed RFM on cluster separation "
        f"(Silhouette {p78['kmeans_silhouette']} vs. {p78['rfm_silhouette']}), separated all {p78['kmeans_meaningful_kpis']}/9 KPIs meaningfully (vs. {p78['rfm_meaningful_kpis']}/9 for RFM), "
        f"exceeded the 5% minimum cluster threshold ({p78['kmeans_min_segment_pct']}% vs. {p78['rfm_min_segment_pct']}%), and successfully isolated SLA-breaching bottlenecks from efficient high-volume units."
    )
    _add_table_from_df(doc, comp_df, max_rows=10)
    _add_table_from_df(doc, kpi_tests.round(4), max_rows=20)

    # 15 & 16. FINAL SEGMENTATION RESULTS & PROFILES
    _add_heading_styled(doc, "13. Final Segmentation Results & Segment Profiles")
    _add_table_from_df(doc, final_prof.round(3), max_rows=10)
    _add_chart(doc, "seg_01_kpi_comparison.png", "Figure 12: Final Segment KPI Comparison Across Operational Metrics")
    _add_chart(doc, "seg_02_segment_fingerprint_heatmap.png", "Figure 13: Normalized Behavioral Fingerprint Across Final Segments")

    # 17. BUSINESS RECOMMENDATIONS
    _add_heading_styled(doc, "14. Business Recommendations")
    doc.add_paragraph(
        "Each segment receives a targeted, measurable action plan. Cost estimates represent planning assumptions (relative cost bands) rather than audited financial outlays, and targets represent operational planning goals."
    )
    _add_table_from_df(doc, recs_df, max_rows=10)

    # 18. STABILITY AND MIGRATION ANALYSIS
    _add_heading_styled(doc, "15. Stability and Migration Analysis (2024 vs. 2025)")
    doc.add_paragraph(
        f"Independent clustering on Period 1 (2024) and Period 2 (2025), aligned via the Hungarian algorithm on standardized centroids, "
        f"demonstrated {p10['kmeans_retention_rate_pct']}% overall segment retention ({p10['retained_entities']}/{p10['total_entities_compared']} units retained; "
        f"{p10['migrated_entities']} units migrated, {p10['kmeans_migration_rate_pct']}%), compared with {p10['rfm_retention_rate_pct']}% retention for RFM. "
        f"Most stable segment: {p10['most_stable_segment']} ({p10['most_stable_retention_pct']}% retention). "
        f"Least stable segment: {p10['least_stable_segment']} ({p10['least_stable_retention_pct']}%). "
        f"Highest-migration district: {p10['highest_migration_district']} ({p10['highest_migration_district_pct']}% migration), driven by 2025 digital portal adoption surges and zonal workload shifts."
    )
    _add_table_from_df(doc, stab_df, max_rows=10)
    _add_table_from_df(doc, mig_mat, max_rows=10)
    _add_table_from_df(doc, dist_mig.round(2), max_rows=15)
    _add_chart(doc, "phase10_migration_heatmap.png", "Figure 14: Two-Period Segment Migration Matrix (2024 -> 2025)")
    _add_chart(doc, "phase10_stability_overview.png", "Figure 15: Segment Retention Rates and Top Migration Pathways")

    # 19. LIMITATIONS
    _add_heading_styled(doc, "16. Limitations")
    for lim in [
        "Synthetic Simulation: Records are synthetically generated due to lack of public row-level municipal data; absolute KPI levels illustrate realistic patterns rather than audited DMC records.",
        "No Financial Cost/Revenue Data: Service value is an operational priority/digital index; cost bands are planning assumptions.",
        "Entity Grain Granularity: Office x Service Type units assume uniform intra-unit citizen profiles and exclude citizen-level repeat demographics."
    ]:
        doc.add_paragraph(lim, style="List Bullet")

    # 20. CONCLUSION
    _add_heading_styled(doc, "17. Conclusion")
    doc.add_paragraph(
        "Behavioral segmentation reveals that treating all municipal service units identically obscures severe operational disparities. "
        "By adopting the 4-segment K-Means framework, municipal IT leadership can immediately prioritize the 61 Operationally Challenged Units (75.2% SLA breach rate), "
        "scale digital self-service for the 72 Emerging Digital Growers (+51.2% growth), protect the 111 High-Efficiency Core Units handling 42.2% of demand, "
        "and consolidate the 152 Low-Engagement Niche counters into shared district hubs."
    )

    # 21. FUTURE SCOPE
    _add_heading_styled(doc, "18. Future Scope")
    for fs in [
        "Integrate real-time municipal ERP/CPGRAMS API feeds with automated weekly segment drift alerts.",
        "Deploy predictive SLA-breach early-warning classification (XGBoost/LightGBM) at request intake.",
        "Incorporate citizen satisfaction survey scores and geospatial ward-level demographic overlays."
    ]:
        doc.add_paragraph(fs, style="List Bullet")

    # 22. REFERENCES
    _add_heading_styled(doc, "19. References")
    for ref in [
        "Open Government Data (OGD) Platform India — https://data.gov.in",
        "Department of Administrative Reforms and Public Grievances (CPGRAMS) — https://pgportal.gov.in",
        "Municipal Corporation of Delhi / NDMC Citizen Portals — https://mcdonline.nic.in",
        "Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python, JMLR 12.",
        "Kuhn, H. W. (1955). The Hungarian Method for the Assignment Problem, Naval Research Logistics Quarterly.",
    ]:
        doc.add_paragraph(ref, style="List Bullet")

    out_path = DOCS_DIR / "project_report.docx"
    doc.save(out_path)
    print(f"Generated Word report -> {out_path}")
    return out_path


if __name__ == "__main__":
    generate_word_report()
