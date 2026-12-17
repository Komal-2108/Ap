"""Generate and execute all 8 project Jupyter notebooks in notebooks/."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"


def _make_nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb_cells = []
    for kind, src in cells:
        if kind == "md":
            nb_cells.append(nbf.v4.new_markdown_cell(src.strip()))
        else:
            nb_cells.append(nbf.v4.new_code_cell(src.strip()))
    nb["cells"] = nb_cells
    return nb


SETUP_CODE = """
import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np
from IPython.display import display, Image

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.utils import load_config, resolve_path
cfg = load_config()
"""


def build_all_notebooks() -> list[Path]:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    specs: dict[str, list[tuple[str, str]]] = {}

    # 01
    specs["01_data_understanding.ipynb"] = [
        ("md", "# Phase 1: Data Understanding & Collection\n\n## Synthetic Data Disclosure\nPublic open data platforms (OGD India `data.gov.in`, Delhi Government / MCD / NDMC portals, CPGRAMS) were investigated. Row-level citizen service request logs (~800,000 records with office codes, SLAs, timestamps, and grievance flags) are not publicly published due to PII constraints. Therefore, this project uses a reproducible synthetic dataset (`random_seed = 42`) simulating the fictional Delhi Municipal Corporation IT Cell from `2024-01-01` to `2025-12-31`."),
        ("code", SETUP_CODE),
        ("code", """
from src.data.generate_dataset import run_data_understanding, build_data_dictionary
raw_path = resolve_path(cfg["paths"]["raw_data"])
raw_df = pd.read_parquet(raw_path)
print(f"Raw dataset shape: {raw_df.shape}")
display(raw_df.head(5))
"""),
        ("code", """
data_dict = build_data_dictionary()
display(data_dict)
quality_profile = pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase1_initial_quality_profile.csv")
display(quality_profile)
with open(resolve_path(cfg["paths"]["reports_dir"]) / "phase1_data_understanding_summary.json") as f:
    print(json.dumps(json.load(f), indent=2))
"""),
    ]

    # 02
    specs["02_data_cleaning.ipynb"] = [
        ("md", "# Phase 2: Data Cleaning & Preprocessing\n\nImplements auditable business rules for deduplication, multi-format date parsing, legacy office-code harmonization, free-text status standardization, missing-closure-date rules (never blindly marking missing closure dates as Closed), turnaround time recomputation, and 99.5th-percentile Winsorization."),
        ("code", SETUP_CODE),
        ("code", """
audit_df = pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase2_cleaning_audit_log.csv")
display(audit_df)
qa_comp = pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase2_before_after_quality.csv")
display(qa_comp)
with open(resolve_path(cfg["paths"]["reports_dir"]) / "phase2_cleaning_summary.json") as f:
    print(json.dumps(json.load(f), indent=2))
"""),
        ("code", """
clean_df = pd.read_parquet(resolve_path(cfg["paths"]["cleaned_data"]))
print("Cleaned shape:", clean_df.shape)
print("\\nCanonical Status Distribution:")
display(clean_df["service_status"].value_counts(dropna=False).to_frame("count"))
"""),
    ]

    # 03
    specs["03_exploratory_data_analysis.ipynb"] = [
        ("md", "# Phase 3/4: Exploratory Data Analysis (EDA)\n\nExamines service demand distributions, district & department disparities, office-level turnaround bottlenecks, seasonality, SLA breaches, grievance closure, skewness (`log1p` transformation), and feature correlations across 787,055 cleaned citizen service requests."),
        ("code", SETUP_CODE),
        ("code", """
with open(resolve_path(cfg["paths"]["reports_dir"]) / "phase4_eda_observations.json") as f:
    obs = json.load(f)
print(json.dumps(obs, indent=2))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "eda_service_performance.csv"))
"""),
        ("code", """
charts_dir = resolve_path(cfg["paths"]["charts_dir"])
for chart_name in [
    "eda_01_service_distribution.png",
    "eda_04_office_turnaround_time.png",
    "eda_06_seasonal_patterns.png",
    "eda_07_sla_breach_heatmap.png",
    "eda_12_turnaround_distribution.png",
    "eda_13_service_performance_matrix.png",
]:
    print(chart_name)
    display(Image(filename=str(charts_dir / chart_name)))
"""),
    ]

    # 04
    specs["04_feature_engineering.ipynb"] = [
        ("md", "# Phase 3: Behavioral Feature Engineering\n\n## Entity Grain Justification\nWe define **Service Delivery Unit (`office_code × service_type`)** as our consistent analytical grain (33 zonal offices × 12 service types = 396 units). Aggregating solely at District (11) or Department (6) masks intra-district office bottlenecks and service-specific SLA dynamics."),
        ("code", SETUP_CODE),
        ("code", """
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase3_grain_comparison.csv"))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase3_feature_definitions.csv"))
"""),
        ("code", """
entity_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_features"]))
print("Entity analytical table shape:", entity_df.shape)
display(entity_df.head(5))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase3_feature_summary_stats.csv"))
"""),
    ]

    # 05
    specs["05_rfm_segmentation.ipynb"] = [
        ("md", "# Phase 5: RFM-Style Segmentation\n\nAdapts Recency (`recency_days` operational tiers), Frequency (`frequency` quartiles), and Value (`total_operational_value` proxy quartiles, explicitly distinct from financial revenue) into transparent rule-based segments."),
        ("code", SETUP_CODE),
        ("code", """
rfm_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_rfm"]))
display(rfm_df[["entity_id", "R_score", "F_score", "V_score", "RFM_code", "rfm_segment"]].head(8))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase5_rfm_segment_profile.csv"))
display(Image(filename=str(resolve_path(cfg["paths"]["charts_dir"]) / "rfm_01_segment_overview.png")))
"""),
    ]

    # 06
    specs["06_kmeans_clustering.ipynb"] = [
        ("md", "# Phase 6: K-Means Behavioral Clustering\n\nScreens collinear features (`|r| > 0.85`), applies `log1p` transformation to skewed features, standardizes via `StandardScaler`, evaluates `k = 2..8` using Elbow Inertia, Silhouette Score, Calinski-Harabasz, Davies-Bouldin, and the `>= 5%` minimum cluster size criterion."),
        ("code", SETUP_CODE),
        ("code", """
with open(resolve_path(cfg["paths"]["models_dir"]) / "kmeans_metadata.json") as f:
    print(json.dumps(json.load(f), indent=2))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase6_kmeans_k_selection.csv"))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase6_kmeans_cluster_profile.csv"))
"""),
        ("code", """
charts_dir = resolve_path(cfg["paths"]["charts_dir"])
for c in ["kmeans_01_elbow_silhouette.png", "kmeans_02_cluster_distribution.png", "kmeans_03_pca_2d_clusters.png"]:
    display(Image(filename=str(charts_dir / c)))
"""),
    ]

    # 07
    specs["07_model_comparison.ipynb"] = [
        ("md", "# Phase 7–9: Model Comparison, Profiling & Business Recommendations\n\nCompares RFM-style segmentation against K-Means clustering on cluster separation (Silhouette), Kruskal-Wallis KPI differentiation, segment sizes, operational actionability, and implementation complexity."),
        ("code", SETUP_CODE),
        ("code", """
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase7_model_comparison.csv"))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase7_kpi_separation_tests.csv"))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase8_final_segment_profile.csv"))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase9_business_recommendations.csv"))
"""),
        ("code", """
charts_dir = resolve_path(cfg["paths"]["charts_dir"])
display(Image(filename=str(charts_dir / "seg_01_kpi_comparison.png")))
display(Image(filename=str(charts_dir / "seg_02_segment_fingerprint_heatmap.png")))
"""),
    ]

    # 08
    specs["08_stability_analysis.ipynb"] = [
        ("md", "# Phase 10: Two-Period Segment Stability & Migration Analysis\n\nSplits data into Period 1 (`2024`) and Period 2 (`2025`), runs K-Means independently on each period, aligns cluster labels via the Hungarian algorithm (`linear_sum_assignment`) on standardized centroids, and quantifies entity retention and cross-segment migration."),
        ("code", SETUP_CODE),
        ("code", """
with open(resolve_path(cfg["paths"]["reports_dir"]) / "phase10_stability_summary.json") as f:
    print(json.dumps(json.load(f), indent=2))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase10_stability_summary.csv"))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "segment_migration_matrix.csv", index_col=0))
display(pd.read_csv(resolve_path(cfg["paths"]["tables_dir"]) / "phase10_district_migration_drivers.csv"))
"""),
        ("code", """
charts_dir = resolve_path(cfg["paths"]["charts_dir"])
display(Image(filename=str(charts_dir / "phase10_migration_heatmap.png")))
display(Image(filename=str(charts_dir / "phase10_stability_overview.png")))
"""),
    ]

    paths: list[Path] = []
    for fname, cell_specs in specs.items():
        nb_path = NB_DIR / fname
        nb = _make_nb(cell_specs)
        with open(nb_path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        paths.append(nb_path)
    return paths


def execute_all_notebooks(paths: list[Path]) -> None:
    for p in paths:
        print(f"Executing {p.name}...")
        subprocess.run(
            [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(p)],
            check=True,
        )


if __name__ == "__main__":
    nb_paths = build_all_notebooks()
    execute_all_notebooks(nb_paths)
    print(f"Generated and executed {len(nb_paths)} notebooks successfully.")
