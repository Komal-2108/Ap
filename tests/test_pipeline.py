"""Comprehensive unit and integration tests for the Citizen Service Segmentation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.generate_dataset import OFFICE_CODE_LEGACY_MAP
from src.features.build_features import compute_entity_features
from src.preprocessing.clean_data import STATUS_CANONICAL_MAP
from src.segmentation.rfm_segmentation import run_rfm_segmentation
from src.utils import load_config, resolve_path


def test_config_and_data_validation():
    cfg = load_config()
    raw_path = resolve_path(cfg["paths"]["raw_data"])
    clean_path = resolve_path(cfg["paths"]["cleaned_data"])
    assert raw_path.exists(), "Raw dataset parquet must exist."
    assert clean_path.exists(), "Cleaned dataset parquet must exist."

    clean_df = pd.read_parquet(clean_path)
    assert len(clean_df) > 700_000
    assert clean_df["request_id"].is_unique, "request_id must be unique after deduplication."
    assert (clean_df["service_type"].astype(str) != "UNKNOWN").all()


def test_preprocessing_business_rules():
    cfg = load_config()
    clean_df = pd.read_parquet(resolve_path(cfg["paths"]["cleaned_data"]))

    # Legacy office codes must be fully harmonized
    legacy_codes = set(OFFICE_CODE_LEGACY_MAP.keys())
    assert not clean_df["office_code"].astype(str).isin(legacy_codes).any()

    # Canonical statuses only
    allowed_statuses = {"Closed", "Open", "Pending", "Rejected", "Cancelled"}
    assert set(clean_df["service_status"].astype(str).unique()).issubset(allowed_statuses)

    # Every Closed record must have a valid closure_date & valid non-negative turnaround_time
    closed = clean_df[clean_df["service_status"] == "Closed"]
    assert closed["closure_date"].notna().all()
    assert (closed["turnaround_time"].dropna() >= 0).all()

    # Open/Pending records must NOT have closure_date
    active = clean_df[clean_df["service_status"].isin(["Open", "Pending"])]
    assert active["closure_date"].isna().all()


def test_feature_engineering_and_entity_grain():
    cfg = load_config()
    entity_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_features"]))
    assert len(entity_df) == 396, "Expected 33 offices x 12 services = 396 entities."
    assert entity_df["entity_id"].is_unique
    for rate_col in ["sla_breach_rate", "grievance_rate", "grievance_closure_rate", "pending_request_rate", "service_completion_rate", "digital_adoption_rate"]:
        assert (entity_df[rate_col] >= 0.0).all() and (entity_df[rate_col] <= 1.0).all()

    # Verify compute_entity_features works deterministically on a synthetic slice
    clean_df = pd.read_parquet(resolve_path(cfg["paths"]["cleaned_data"])).head(5000)
    sub_feat = compute_entity_features(clean_df)
    assert not sub_feat.empty
    assert "frequency" in sub_feat.columns and "recency_days" in sub_feat.columns


def test_rfm_scoring_deterministic():
    cfg = load_config()
    entity_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_features"]))
    rfm1 = run_rfm_segmentation(entity_df, cfg=cfg, save_outputs=False)
    rfm2 = run_rfm_segmentation(entity_df, cfg=cfg, save_outputs=False)
    assert rfm1["rfm_segment"].equals(rfm2["rfm_segment"])
    assert rfm1["R_score"].isin([1, 2, 3, 4]).all()
    assert rfm1["F_score"].isin([1, 2, 3, 4]).all()
    assert rfm1["V_score"].isin([1, 2, 3, 4]).all()


def test_kmeans_clustering_and_artifacts():
    cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    assert (models_dir / "kmeans_model.joblib").exists()
    assert (models_dir / "kmeans_scaler.joblib").exists()
    assert (models_dir / "kmeans_metadata.json").exists()

    with open(models_dir / "kmeans_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["best_silhouette"] > 0.25

    km_df = pd.read_parquet(resolve_path(cfg["paths"]["entity_kmeans"]))
    shares = km_df["kmeans_segment"].value_counts(normalize=True) * 100
    assert (shares >= float(cfg["segmentation"]["min_segment_share_pct"])).all()


def test_segment_profiling_and_recommendations():
    cfg = load_config()
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    prof = pd.read_csv(tables_dir / "phase8_final_segment_profile.csv")
    recs = pd.read_csv(tables_dir / "phase9_business_recommendations.csv")
    clean_df = pd.read_parquet(resolve_path(cfg["paths"]["cleaned_data"]))

    assert prof["entity_count"].sum() == 396
    assert prof["service_request_volume"].sum() == len(clean_df)
    assert set(prof["segment_name"]) == set(recs["segment_name"])
    assert not recs["target_improvement"].isna().any()


def test_stability_and_migration_calculations():
    cfg = load_config()
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    with open(reports_dir / "phase10_stability_summary.json", "r", encoding="utf-8") as f:
        stab = json.load(f)
    assert stab["retained_entities"] + stab["migrated_entities"] == stab["total_entities_compared"] == 396
    assert np.isclose(stab["kmeans_retention_rate_pct"] + stab["kmeans_migration_rate_pct"], 100.0, atol=0.05)

    mig_mat = pd.read_csv(resolve_path(cfg["paths"]["migration_matrix"]), index_col=0)
    assert int(mig_mat.loc["Total", "Total"]) == 396
