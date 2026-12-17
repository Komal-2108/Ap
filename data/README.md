# Data Directory Documentation

## Provenance & Synthetic Data Disclosure

Prior to creating this dataset, public open government data sources were investigated—including the **Open Government Data (OGD) Platform India (`data.gov.in`)**, **Delhi Government / MCD / NDMC public portals**, and **CPGRAMS** statistical reports. While aggregated state-level grievance summaries exist, **no publicly downloadable, row-level municipal citizen service request dataset** (~800,000 records) containing anonymized citizen IDs, zonal office codes, request/closure timestamps, SLA thresholds, turnaround times, and grievance resolution flags is available in the public domain due to PII and administrative privacy constraints.

Accordingly, **this project uses a reproducible, realistically structured synthetic dataset** simulating **800,000 citizen service requests** across 11 districts, 33 zonal offices, 6 municipal departments, and 12 citizen service types of a fictional **Delhi Municipal Corporation IT Cell** over a 24-month window (`2024-01-01` to `2025-12-31`).

> **Disclaimer:** All records are synthetically generated (`random_seed: 42`) for analytical demonstration and methodology validation. They do not represent actual citizen records or official Delhi Municipal Corporation operational metrics.

## Directory Layout

- `data/raw/`: Raw synthetic dataset (`citizen_service_requests_raw.parquet`, plus a 5,000-row inspection sample CSV). Ignored by Git due to file size; regenerate with `python -m src.data.generate_dataset`.
- `data/processed/`: Cleaned request-level dataset (`citizen_service_requests_cleaned.parquet`) and entity-level analytical datasets (`entity_features.parquet`, `entity_rfm_segments.parquet`, `entity_kmeans_segments.parquet`, `entity_final_segments.parquet`, `period1_segments.parquet`, `period2_segments.parquet`).

## Regeneration Instructions

```bash
python -m src.data.generate_dataset
python scripts/run_pipeline.py
```
