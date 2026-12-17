# Methodology Documentation — Citizen Service Segmentation Study

## 1. Data Sourcing & Synthetic Simulation Disclosure
- Open data repositories (OGD India `data.gov.in`, Delhi Government / MCD / NDMC portals, and CPGRAMS) were checked prior to data construction. Because row-level citizen service request logs (~800k records with office codes, timestamps, SLA thresholds, and grievance flags) are unavailable publicly due to PII regulations, a reproducible synthetic dataset (`random_seed = 42`) was generated.
- All outputs clearly disclose that the data is synthetic and built for analytical demonstration.

## 2. Cleaning & Business Rules (Phase 2)
1. **Primary Key & Service Validation**: Drop rows lacking `request_id` or labeled `service_type == "UNKNOWN"`.
2. **Date Normalization**: Parse mixed string formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `DD-Mon-YYYY`) and drop invalid/future `request_date` records.
3. **Office Code Harmonization**: Map 6 legacy office identifiers (`OLD-*`) used prior to `2025-04-01` to canonical `DMC-*` codes.
4. **Status & Missing-Closure Rules**:
   - Standardize 23 raw status variants into 5 canonical states: `Closed`, `Open`, `Pending`, `Rejected`, `Cancelled`.
   - Never classify applications missing `closure_date` as `Closed`. Any record marked `Closed` without a valid `closure_date` is flagged (`missing_closure_reclassified_flag`) and reclassified as `Pending`.
   - `Open` and `Pending` records have `closure_date = NaT` and `turnaround_time = NaN`.
5. **Deduplication**: Deduplicate on `request_id`, prioritizing records with complete closure information.
6. **Turnaround Time & Outliers**: Compute exact `(closure_date - request_date).days` only for valid terminal states; nullify impossible values (`< 0` or `> 365` days); flag IQR outliers; Winsorize at the 99.5th percentile for mean-sensitive aggregations while preserving median TAT.

## 3. Feature Engineering & Grain Selection (Phase 3)
- **Entity Grain**: `office_code × service_type` (**396 Service Delivery Units** across 33 offices and 12 services).
- **Operational Value Proxy**: `service_value` combines service priority weight and digital channel adoption—explicitly distinguished from financial revenue.

## 4. Segmentation, Comparison & Two-Period Stability (Phases 5–10)
- **RFM-Style Segmentation**: Tie-aware operational recency tiers (R) + rank-quartile Frequency (F) and Operational Value (V).
- **K-Means Clustering**: Collinearity screening (`|r| > 0.85`), `log1p` transform on skewed positive features, `StandardScaler`, Elbow + Silhouette + Calinski-Harabasz evaluation across `k=2..8` enforcing `>= 5%` minimum segment size.
- **Two-Period Stability**: Independent clustering on 2024 vs. 2025 using within-period z-standardization and Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) centroid alignment.
