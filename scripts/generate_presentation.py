"""Phase 13: Generate Executive Business Presentation (docs/business_presentation.pptx).

Produces a 15-slide widescreen PowerPoint deck for the Municipal Corporation Business Head,
dynamically populated from verified project outputs and visualizations.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "outputs" / "tables"
CHARTS_DIR = ROOT / "outputs" / "charts"
REPORTS_DIR = ROOT / "outputs" / "reports"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"

NAVY = RGBColor(27, 73, 101)
TEAL = RGBColor(42, 157, 143)
AMBER = RGBColor(202, 103, 2)
RED = RGBColor(174, 32, 18)
DARK = RGBColor(30, 41, 59)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)


def _add_header(slide, title: str, subtitle: str = "") -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tf = bar.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.55)
    tf.margin_top = Inches(0.14)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = subtitle
        r2.font.size = Pt(12)
        r2.font.color.rgb = RGBColor(203, 213, 225)


def _add_footer(slide, slide_num: int) -> None:
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(7.1), Inches(12.2), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = f"Delhi Municipal Corporation IT Cell (Synthetic Analytical Case Study)  |  Slide {slide_num}"
    r.font.size = Pt(9.5)
    r.font.color.rgb = MUTED


def _add_bullets(slide, left: float, top: float, width: float, height: float, items: list[tuple[str, str]], font_size: int = 14) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r1 = p.add_run()
        r1.text = f"• {lead}: " if lead else "• "
        r1.font.bold = True
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = DARK


def _add_kpi_card(slide, left: float, top: float, width: float, height: float, label: str, value: str, accent: RGBColor = TEAL) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = accent
    card.line.width = Pt(1.5)

    tf = card.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.15)
    tf.margin_top = Inches(0.14)
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = value
    r1.font.size = Pt(24)
    r1.font.bold = True
    r1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = label
    r2.font.size = Pt(11)
    r2.font.color.rgb = MUTED


def _add_image_if_exists(slide, filename: str, left: float, top: float, width: float | None = None, height: float | None = None) -> None:
    path = CHARTS_DIR / filename
    if path.exists():
        kwargs = {}
        if width is not None:
            kwargs["width"] = Inches(width)
        if height is not None:
            kwargs["height"] = Inches(height)
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), **kwargs)


def _add_styled_table(slide, df: pd.DataFrame, left: float, top: float, width: float, height: float, font_size: int = 10) -> None:
    rows, cols = len(df) + 1, len(df.columns)
    table_shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table

    for j, col in enumerate(df.columns):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = str(col).replace("_", " ").title()
        r.font.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = WHITE

    for i, row in enumerate(df.itertuples(index=False), start=1):
        bg = LIGHT_BG if i % 2 == 0 else WHITE
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = f"{val:.2f}" if isinstance(val, float) else str(val)
            r.font.size = Pt(font_size - 0.5)
            r.font.color.rgb = DARK


def generate_presentation() -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "phase1_data_understanding_summary.json") as f:
        p1 = json.load(f)
    with open(REPORTS_DIR / "phase2_cleaning_summary.json") as f:
        p2 = json.load(f)
    with open(REPORTS_DIR / "phase4_eda_observations.json") as f:
        p4 = json.load(f)
    with open(MODELS_DIR / "kmeans_metadata.json") as f:
        km_meta = json.load(f)
    with open(REPORTS_DIR / "phase7_8_comparison_summary.json") as f:
        p78 = json.load(f)
    with open(REPORTS_DIR / "phase10_stability_summary.json") as f:
        p10 = json.load(f)

    final_prof = pd.read_csv(TABLES_DIR / "phase8_final_segment_profile.csv")
    recs_df = pd.read_csv(TABLES_DIR / "phase9_business_recommendations.csv")
    comp_df = pd.read_csv(TABLES_DIR / "phase7_model_comparison.csv")
    stab_df = pd.read_csv(TABLES_DIR / "phase10_stability_summary.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # 1. Title Slide
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.8), Inches(0.14), Inches(3.6))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = TEAL
    accent_bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.2), Inches(1.8), Inches(11.0), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    r1 = tf.paragraphs[0].add_run()
    r1.text = "CITIZEN SERVICE SEGMENTATION STUDY"
    r1.font.size = Pt(40)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p_sub = tf.add_paragraph()
    p_sub.space_before = Pt(12)
    r2 = p_sub.add_run()
    r2.text = "Data-Driven Strategies for Improving E-Governance Service Delivery"
    r2.font.size = Pt(22)
    r2.font.color.rgb = RGBColor(165, 243, 252)

    p_meta = tf.add_paragraph()
    p_meta.space_before = Pt(28)
    r3 = p_meta.add_run()
    r3.text = (
        "Delhi Municipal Corporation IT Cell (Fictional Case Study)\n"
        "YuvaIntern – E-Governance Data Analytics Specialist Internship\n"
        "800,000 Raw Records | 396 Service Delivery Units | 2024–2025"
    )
    r3.font.size = Pt(14)
    r3.font.color.rgb = RGBColor(203, 213, 225)

    # 2. Executive Summary
    s2 = prs.slides.add_slide(blank_layout)
    _add_header(s2, "Executive Summary", "From uniform municipal administration to targeted, behavioral service delivery")
    _add_kpi_card(s2, 0.55, 1.35, 2.85, 1.25, "Validated Service Requests", f"{p2['cleaned_rows']:,}", NAVY)
    _add_kpi_card(s2, 3.65, 1.35, 2.85, 1.25, "Service Delivery Units", "396 (33 Offices x 12)", TEAL)
    _add_kpi_card(s2, 6.75, 1.35, 2.85, 1.25, "Overall SLA Breach Rate", f"{p4['overall_sla_breach_rate_pct']}%", RED)
    _add_kpi_card(s2, 9.85, 1.35, 2.90, 1.25, "2024->2025 Retention", f"{p10['kmeans_retention_rate_pct']}%", AMBER)
    _add_bullets(s2, 0.6, 2.95, 12.1, 3.8, [
        ("Key Finding", f"K-Means (k={km_meta['optimal_k']}) outperforms RFM (Silhouette {p78['kmeans_silhouette']} vs. {p78['rfm_silhouette']}) and separates all 9/9 operational KPIs."),
        ("Critical Bottleneck", "61 Operationally Challenged Units (15.4% of units, 21.1% of volume) drive a 75.2% SLA breach rate and 32.4% grievance escalation rate."),
        ("Core Strength", "111 High-Efficiency Core Units handle 42.2% of demand at a 6.6-day average turnaround and 91.5% grievance closure."),
        ("Strategic Opportunity", "152 Low-Engagement Niche Units (-2.1% growth) can be hub-consolidated to reallocate staff toward overburdened and fast-growing (+51.2%) digital units."),
    ], font_size=15)
    _add_footer(s2, 2)

    # 3. Business Problem
    s3 = prs.slides.add_slide(blank_layout)
    _add_header(s3, "Business Problem", "Why uniform treatment across offices, services, and districts fails citizens")
    _add_bullets(s3, 0.65, 1.45, 5.8, 5.2, [
        ("Uniform Resource Allocation", "All 33 zonal offices and 12 services receive identical SLA tracking and static staffing."),
        ("Hidden Office Bottlenecks", f"Office avg turnaround ranges widely from {p4['fastest_office']} ({p4['fastest_office_avg_tat']}d) to {p4['slowest_office']} ({p4['slowest_office_avg_tat']}d)."),
        ("Wasted Capacity", "Low-volume routine counters consume fixed clerical bandwidth while high-pressure zones accumulate backlogs."),
        ("Pendency & Grievances", f"Overall grievance rate is {p4['overall_grievance_rate_pct']}%, spiking sharply when mandated SLAs are breached."),
        ("Unmodeled Demand Shifts", "Monsoon sanitation/drainage surges and rapid 2025 digital portal adoption strain unscaled services."),
    ], font_size=14)
    _add_image_if_exists(s3, "eda_04_office_turnaround_time.png", 6.65, 1.35, width=6.1)
    _add_footer(s3, 3)

    # 4. Project Objectives
    s4 = prs.slides.add_slide(blank_layout)
    _add_header(s4, "Project Objectives", "End-to-end analytics, segmentation, stability testing, and executive roadmap")
    _add_bullets(s4, 0.7, 1.5, 11.9, 5.2, [
        ("1. Data Sourcing & Simulation", "Investigate OGD India / Delhi portals and construct a transparently documented 800,000-record simulation."),
        ("2. Auditable Preprocessing", "Resolve duplicates, mixed date formats, messy statuses, legacy office codes, and missing-closure-date rules."),
        ("3. Entity Grain & Features", "Engineer RFM and operational KPIs across 396 Service Delivery Units (Office x Service Type)."),
        ("4. Segmentation & Comparison", "Evaluate rule-based RFM vs. K-Means clustering via Silhouette, Kruskal-Wallis KPI tests, and >=5% size rules."),
        ("5. Stability & Action Plan", "Validate 2024 vs. 2025 segment retention via Hungarian centroid alignment and define measurable actions per segment."),
    ], font_size=15)
    _add_footer(s4, 4)

    # 5. Dataset Overview
    s5 = prs.slides.add_slide(blank_layout)
    _add_header(s5, "Dataset Overview", "Synthetic analytical case study (seed=42) after public row-level data check")
    _add_kpi_card(s5, 0.6, 1.35, 2.8, 1.2, "Raw Records", f"{p1['total_records']:,}", NAVY)
    _add_kpi_card(s5, 3.7, 1.35, 2.8, 1.2, "Districts & Offices", "11 Districts / 33 Offices", TEAL)
    _add_kpi_card(s5, 6.8, 1.35, 2.8, 1.2, "Departments / Services", "6 Depts / 12 Services", AMBER)
    _add_kpi_card(s5, 9.9, 1.35, 2.8, 1.2, "Time Horizon", "Jan 2024 – Dec 2025", NAVY)
    _add_bullets(s5, 0.65, 2.85, 5.8, 4.0, [
        ("Provenance Disclosure", "OGD India (data.gov.in) and CPGRAMS lack public 800k row-level municipal logs due to PII; synthetic simulation replicates realistic Delhi patterns."),
        ("Realistic Embedded Flaws", "Includes 1.5% duplicates, 23 raw status strings, 6 mid-year legacy office re-codifications, mixed dates, and right-skewed TATs."),
        ("Operational Value Proxy", "service_value reflects priority tier + digital channel index (explicitly NOT financial revenue)."),
    ], font_size=13.5)
    _add_image_if_exists(s5, "eda_01_service_distribution.png", 6.65, 2.8, width=6.1)
    _add_footer(s5, 5)

    # 6. Data Quality & Preprocessing
    s6 = prs.slides.add_slide(blank_layout)
    _add_header(s6, "Data Quality & Preprocessing", "Strict business rules prevent missing closure dates from inflating completion metrics")
    _add_bullets(s6, 0.65, 1.4, 5.8, 5.3, [
        ("Deduplication & Validation", f"Filtered invalid keys/dates and deduplicated on request_id ({p2['initial_rows']:,} -> {p2['cleaned_rows']:,} records)."),
        ("Office Harmonization", f"Mapped {p2['legacy_office_codes_harmonized']:,} legacy pre-April 2025 office codes to canonical DMC identifiers."),
        ("Missing-Closure Business Rule", f"Reclassified {p2['closed_without_date_reclassified']:,} unverified 'Closed' rows lacking closure dates into 'Pending'."),
        ("TAT & Outlier Control", f"Fixed {p2['invalid_raw_tat_fixed']:,} invalid raw TATs and Winsorized valid TATs at 99.5th percentile ({p2['winsorization_cap_days']}d)."),
    ], font_size=14)
    _add_image_if_exists(s6, "eda_09_missing_values_comparison.png", 6.65, 1.5, width=6.1)
    _add_footer(s6, 6)

    # 7. Key EDA Findings
    s7 = prs.slides.add_slide(blank_layout)
    _add_header(s7, "Key EDA Findings", "Strong seasonality, skewed turnaround times, and localized SLA hotspots")
    _add_image_if_exists(s7, "eda_06_seasonal_patterns.png", 0.55, 1.3, width=6.1)
    _add_image_if_exists(s7, "eda_07_sla_breach_heatmap.png", 6.75, 1.3, width=6.0)
    _add_bullets(s7, 0.65, 5.2, 12.0, 1.7, [
        ("Seasonality & Skew", f"Monsoon surges (Jul–Sep) hit Sanitation & Desilting; TAT skewness drops from {p4['tat_skewness_raw']} to {p4['tat_skewness_log1p']} under log1p."),
        ("District Hotspots", "North West, North East, and West districts exhibit the heaviest SLA breach rates (>50% in high-pressure services)."),
    ], font_size=13)
    _add_footer(s7, 7)

    # 8. Feature Engineering
    s8 = prs.slides.add_slide(blank_layout)
    _add_header(s8, "Feature Engineering & Entity Grain", "396 Service Delivery Units (Office x Service Type) balance granularity and statistical power")
    _add_bullets(s8, 0.65, 1.4, 5.8, 5.3, [
        ("Chosen Grain", "Office x Service Type (396 units, ~1,988 requests/unit) pinpoints exact local bottlenecks missed by District/Department totals."),
        ("RFM Dimensions", "Recency (days since latest request), Frequency (request volume), Value (priority-weighted operational index)."),
        ("Operational KPIs", "Median TAT, SLA breach rate, grievance rate, grievance closure rate, pending rate, growth rate, seasonality, digital share."),
        ("Collinearity Screening", "Dropped total_operational_value & avg_turnaround_time (|r| > 0.85) to prevent double-counting in clustering."),
    ], font_size=13.5)
    _add_image_if_exists(s8, "eda_11_correlation_heatmap.png", 6.7, 1.25, width=6.0)
    _add_footer(s8, 8)

    # 9. RFM Segmentation
    s9 = prs.slides.add_slide(blank_layout)
    _add_header(s9, "RFM-Style Segmentation", "Transparent rule-based tiers lack operational bottleneck separation")
    _add_image_if_exists(s9, "rfm_01_segment_overview.png", 0.55, 1.35, width=7.5)
    _add_bullets(s9, 8.25, 1.5, 4.6, 5.0, [
        ("Methodology", "Operational recency tiers (R=1..4) combined with quartile-scored Frequency (F) and Operational Value (V)."),
        ("Limitation 1", "Smallest RFM tier holds 4.8% of units (<5% threshold)."),
        ("Limitation 2", "Negative behavioral Silhouette (-0.0316): merges fast Core units and SLA-breaching Challenged units into the same high-RFM bucket."),
    ], font_size=13.5)
    _add_footer(s9, 9)

    # 10. K-Means Clustering
    s10 = prs.slides.add_slide(blank_layout)
    _add_header(s10, "K-Means Clustering & Model Selection", "k=4 achieves optimal behavioral separation and satisfies all validation criteria")
    _add_image_if_exists(s10, "kmeans_01_elbow_silhouette.png", 0.55, 1.25, width=6.2)
    _add_image_if_exists(s10, "kmeans_03_pca_2d_clusters.png", 6.85, 1.25, width=5.9)
    _add_styled_table(s10, comp_df.head(5), 0.6, 4.95, 12.1, 2.0, font_size=10)
    _add_footer(s10, 10)

    # 11. Final Segment Profiles
    s11 = prs.slides.add_slide(blank_layout)
    _add_header(s11, "Final Segment Profiles (K-Means, k=4)", "Every segment differs meaningfully across volume, TAT, SLA breach, grievances, and growth")
    prof_disp = final_prof[
        ["segment_id", "segment_name", "entity_count", "volume_pct", "avg_turnaround_time", "sla_breach_rate", "grievance_rate", "request_growth_rate"]
    ].copy()
    prof_disp["sla_breach_rate"] = (prof_disp["sla_breach_rate"] * 100).round(1).astype(str) + "%"
    prof_disp["grievance_rate"] = (prof_disp["grievance_rate"] * 100).round(1).astype(str) + "%"
    prof_disp["request_growth_rate"] = (prof_disp["request_growth_rate"] * 100).round(1).astype(str) + "%"
    _add_styled_table(s11, prof_disp, 0.55, 1.25, 12.2, 2.1, font_size=10)
    _add_image_if_exists(s11, "seg_01_kpi_comparison.png", 2.0, 3.45, width=9.2)
    _add_footer(s11, 11)

    # 12. Segment Migration & Stability
    s12 = prs.slides.add_slide(blank_layout)
    _add_header(s12, "Segment Migration & Stability (2024 -> 2025)", "Independent two-period clustering aligned via Hungarian centroid matching")
    _add_image_if_exists(s12, "phase10_migration_heatmap.png", 0.55, 1.3, width=6.4)
    _add_styled_table(s12, stab_df[["segment_name", "p1_entities", "retained_entities", "retention_rate_pct", "stability_classification"]], 7.1, 1.4, 5.7, 2.3, font_size=10)
    _add_bullets(s12, 7.1, 4.0, 5.7, 2.8, [
        ("Overall Retention", f"{p10['kmeans_retention_rate_pct']}% ({p10['retained_entities']}/{p10['total_entities_compared']} units retained same behavioral segment)."),
        ("Most Stable", f"{p10['most_stable_segment']} ({p10['most_stable_retention_pct']}% retention)."),
        ("Migration Drivers", f"2025 digital portal surge and zonal workload shifts drove highest migration in {p10['highest_migration_district']} ({p10['highest_migration_district_pct']}%)."),
    ], font_size=12.5)
    _add_footer(s12, 12)

    # 13. Recommended Actions
    s13 = prs.slides.add_slide(blank_layout)
    _add_header(s13, "Recommended Actions by Segment", "Concrete, measurable interventions with planning assumptions")
    recs_short = recs_df[["segment_id", "segment_name", "recommended_action", "measurable_kpi", "target_improvement", "suggested_timeline"]]
    _add_styled_table(s13, recs_short, 0.55, 1.45, 12.2, 5.1, font_size=10)
    _add_footer(s13, 13)

    # 14. Expected Operational Impact
    s14 = prs.slides.add_slide(blank_layout)
    _add_header(s14, "Expected Operational Impact (Planning Targets)", "Targeted reallocation maximizes citizen satisfaction without expanding headcount")
    _add_bullets(s14, 0.7, 1.5, 11.9, 5.2, [
        ("Backlog & SLA Relief (SEG-03)", "Targeting a 15 pp SLA breach reduction and 30% pendency drop across the 61 Operationally Challenged Units over 6 months."),
        ("Capacity Reallocation (SEG-02 -> SEG-03)", "Consolidating 152 Low-Engagement Niche counters into district hubs frees 15–20% staff hours for high-backlog zones."),
        ("Digital Scalability (SEG-04)", "Proactive portal scaling & SMS/WhatsApp alerts sustain >=75% digital completion despite +51.2% demand growth."),
        ("Core Excellence Protection (SEG-01)", "SOP replication and e-KYC automation preserve >=90% completion across 42.2% of total municipal volume."),
        ("Governance Note", "All targets and cost bands are analytical planning assumptions requiring phased pilot validation before municipal rollout."),
    ], font_size=14.5)
    _add_footer(s14, 14)

    # 15. Conclusion
    s15 = prs.slides.add_slide(blank_layout)
    _add_header(s15, "Conclusion & Roadmap", "Moving from uniform administration to precision e-governance")
    _add_bullets(s15, 0.7, 1.5, 11.9, 5.0, [
        ("Data-Driven Clarity", "787,055 validated requests across 396 units confirm stark operational disparities across Delhi districts and zonal offices."),
        ("Validated Model", f"K-Means clustering (k={km_meta['optimal_k']}, Silhouette={p78['kmeans_silhouette']}) isolates critical bottlenecks far better than RFM."),
        ("Immediate Next Steps (Months 1–3)", "Deploy the interactive Streamlit monitoring dashboard, pilot automated 48h pre-SLA alerts in North West & West offices, and initiate district hub pooling."),
        ("Deliverables Ready", "Reproducible Python pipeline, 8 Jupyter notebooks, interactive Streamlit app, Word technical report, and GitHub-ready codebase."),
    ], font_size=15)
    _add_footer(s15, 15)

    out_path = DOCS_DIR / "business_presentation.pptx"
    prs.save(out_path)
    print(f"Generated PowerPoint presentation -> {out_path}")
    return out_path


if __name__ == "__main__":
    generate_presentation()
