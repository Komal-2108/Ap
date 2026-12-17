# Citizen Service Segmentation Study

**YuvaIntern – E-Governance Data Analytics Specialist Internship**  
*Case Study: Delhi Municipal Corporation IT Cell (Fictional Analytical Simulation)*

---

## 1. Project Overview
Municipal e-governance portals process diverse citizen requests—from 3-day sanitation complaints and 7-day vital records to 30-day building plan approvals—across dozens of zonal offices and districts. Treating every service, office, and district uniformly obscures localized turnaround bottlenecks, underutilized service counters, and rapid digital adoption shifts.

This project builds a complete, reproducible end-to-end data analytics and machine learning solution that cleans **800,000 citizen service requests**, engineers behavioral KPIs across **396 Service Delivery Units (`office_code × service_type`)**, compares **RFM-style segmentation** with **K-Means clustering**, validates two-period stability (`2024` vs. `2025`), and delivers an interactive **Streamlit + Plotly** dashboard, **8 executable Jupyter notebooks**, a formal **Word technical report**, and an **executive PowerPoint deck**.

---

## 2. Problem Statement & Objectives
Management suspects five inefficiencies in current uniform administration:
1. Resources wasted on low-engagement service counters.
2. Fast-growing digital services lacking proactive capacity scaling.
3. Wide turnaround disparities across zonal offices.
4. Elevated pendency and citizen grievances in specific service categories.
5. Unmodeled district-level and seasonal demand spikes.

**Core Objectives:**
- Investigate real-world OGD India / Delhi public data availability and build a transparently documented 800k-record synthetic dataset when row-level public logs are unavailable.
- Implement deterministic preprocessing (deduplication, date parsing, status mapping, legacy office harmonization, missing-closure business rules, and Winsorization).
- Compare RFM-style segmentation and K-Means clustering objectively on cluster separation, KPI differentiation, segment sizes (`>=5%`), and two-period stability.
- Profile final segments, formulate measurable actions, and build executive deliverables.

---

## 3. Dataset Disclosure & Information
Public open data repositories (**OGD India `data.gov.in`**, **Delhi Government / MCD / NDMC portals**, and **CPGRAMS**) were investigated prior to dataset creation. Because row-level municipal request logs (~800k records with office codes, SLAs, timestamps, and grievance flags) are not openly published due to PII protections, this repository uses a **reproducible synthetic dataset** (`random_seed = 42`) simulating **800,000 raw records** (`787,055` validated records post-cleaning) from `2024-01-01` to `2025-12-31` across **11 Delhi districts**, **33 zonal offices**, **6 municipal departments**, and **12 citizen service types**.

> **Disclaimer:** All records are synthetic and created strictly for analytical demonstration. Operational value (`service_value`) represents a priority-and-digital-channel index—not financial revenue.

---

## 4. Technology Stack
- **Core & Data:** Python 3.11, Pandas, NumPy, PyArrow
- **Machine Learning & Stats:** Scikit-learn (`KMeans`, `StandardScaler`, `PCA`, `silhouette_score`), SciPy (`kruskal`, `linear_sum_assignment`), Joblib
- **Visualization & Dashboard:** Matplotlib, Seaborn, Plotly, Streamlit
- **Reporting & Notebooks:** `python-docx`, `python-pptx`, Jupyter (`nbformat`, `nbconvert`)
- **Testing & Config:** Pytest, PyYAML

---

## 5. Repository Structure
```text
citizen-service-segmentation/
├── config.yaml
├── requirements.txt
├── LICENSE
├── .gitignore
├── README.md
├── YUVAINTERN_SUBMISSION_DESCRIPTION.txt
├── data/
│   ├── README.md
│   ├── raw/                     # Generated raw parquet & 5k CSV sample (git-ignored)
│   └── processed/               # Cleaned parquet & entity/period tables (git-ignored)
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_rfm_segmentation.ipynb
│   ├── 06_kmeans_clustering.ipynb
│   ├── 07_model_comparison.ipynb
│   └── 08_stability_analysis.ipynb
├── src/
│   ├── utils.py
│   ├── data/generate_dataset.py
│   ├── preprocessing/clean_data.py
│   ├── features/build_features.py
│   ├── analysis/eda.py
│   ├── segmentation/rfm_segmentation.py
│   ├── segmentation/kmeans_clustering.py
│   └── evaluation/
│       ├── model_comparison_and_profiling.py
│       └── stability_analysis.py
├── models/                      # Persisted Joblib models & metadata (git-ignored)
├── dashboard/
│   └── app.py                   # 12-section interactive Streamlit + Plotly dashboard
├── outputs/
│   ├── charts/                  # EDA, RFM, K-Means, Segment & Migration visuals
│   ├── tables/                  # Profiles, K-selection, KPI tests, Migration matrix
│   └── reports/                 # JSON audit & analytical summaries
├── docs/
│   ├── project_report.docx      # Formal 19-chapter Word technical report
│   ├── business_presentation.pptx # 15-slide executive presentation
│   └── methodology.md
├── scripts/
│   ├── run_pipeline.py
│   ├── generate_notebooks.py
│   ├── generate_report.py
│   └── generate_presentation.py
└── tests/
    └── test_pipeline.py
```

---

## 6. Setup & Reproducibility Instructions

### A. Virtual Environment & Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### B. Regenerate Dataset & Run Full Pipeline
```bash
python scripts/run_pipeline.py --regenerate-raw
```
Or skip raw regeneration if `data/raw/citizen_service_requests_raw.parquet` already exists:
```bash
python scripts/run_pipeline.py
```

### C. Generate & Execute Notebooks, Report, and Presentation
```bash
python scripts/generate_notebooks.py
python scripts/generate_report.py
python scripts/generate_presentation.py
```

### D. Launch Interactive Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```

### E. Run Automated Unit Tests
```bash
pytest -v
```

---

## 7. Key Results & Findings

| Metric / Outcome | Observed Value |
|---|---|
| Raw / Cleaned Requests | `800,000` raw → `787,055` validated (`-1.62%`) |
| Legacy Office Codes Harmonized | `99,689` pre-April 2025 records mapped |
| Missing-Closure Rule Applied | `8,277` unverified `'Closed'` rows reclassified to `'Pending'` |
| Overall Avg / Median TAT | `11.08` days avg / `6.0` days median (99.5th pct cap: `139.0d`) |
| Overall SLA Breach / Grievance Rate | `40.0%` SLA breach \| `15.04%` grievance \| `78.83%` grievance closure |
| Selected Model | **K-Means (`k=4`)** vs. RFM (`5` tiers) |
| Behavioral Silhouette Score | **K-Means: `0.3356`** vs. RFM: `-0.0316` |
| Meaningful KPI Differentiation | **K-Means: `9 / 9` KPIs** (`p < 0.01`) vs. RFM: `3 / 9` KPIs |
| Two-Period Stability (`2024 → 2025`) | **K-Means: `95.71%` retained (`379/396`)** vs. RFM: `79.80%` |

### Final 4 Behavioral Segments (`n = 396` Service Delivery Units)
1. **`SEG-01` High-Efficiency Core Units** (`111` units, `42.18%` volume): `6.57d` avg TAT, `22.6%` SLA breach, `91.5%` grievance closure.
2. **`SEG-02` Low-Engagement Niche Units** (`152` units, `22.68%` volume): `13.56d` avg TAT, `-2.1%` demand growth — candidate for shared district hub consolidation.
3. **`SEG-03` Operationally Challenged Units** (`61` units, `21.07%` volume): `23.05d` avg TAT, `75.2%` SLA breach, `32.4%` grievance rate, `18.8%` pendency — priority intervention target.
4. **`SEG-04` Emerging Digital Growers** (`72` units, `14.06%` volume): `+51.2%` demand growth, `69.5%` digital channel adoption — priority for portal/self-service scaling.

### Key Visualizations
- [Service Performance Matrix](outputs/charts/eda_13_service_performance_matrix.png)
- [Elbow & Silhouette Selection](outputs/charts/kmeans_01_elbow_silhouette.png)
- [PCA 2D Cluster Projection](outputs/charts/kmeans_03_pca_2d_clusters.png)
- [Segment KPI Comparison](outputs/charts/seg_01_kpi_comparison.png)
- [Two-Period Migration Heatmap](outputs/charts/phase10_migration_heatmap.png)

---

## 8. Limitations & Future Scope
- **Limitations:** Synthetic simulation due to absence of public 800k row-level municipal logs; cost bands and target improvements are analytical planning assumptions rather than audited financial savings.
- **Future Scope:** Live municipal ERP/CPGRAMS API ingestion, request-level predictive SLA breach classification, and ward-level socio-demographic overlays.
