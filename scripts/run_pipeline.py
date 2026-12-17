"""End-to-end reproducible pipeline runner (Phases 1 through 10)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.eda import run_eda
from src.data.generate_dataset import generate_raw_dataset, run_data_understanding
from src.evaluation.model_comparison_and_profiling import run_comparison_and_profiling
from src.evaluation.stability_analysis import run_stability_analysis
from src.features.build_features import run_feature_engineering
from src.preprocessing.clean_data import run_preprocessing
from src.segmentation.kmeans_clustering import run_kmeans_clustering
from src.segmentation.rfm_segmentation import run_rfm_segmentation
from src.utils import get_logger, load_config

logger = get_logger("run_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Citizen Service Segmentation end-to-end pipeline.")
    parser.add_argument("--regenerate-raw", action="store_true", help="Force regeneration of the 800k raw dataset.")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA chart regeneration.")
    args = parser.parse_args()

    cfg = load_config()
    if args.regenerate_raw:
        generate_raw_dataset(cfg)

    logger.info("=== PHASE 1: Data Understanding ===")
    run_data_understanding(cfg)

    logger.info("=== PHASE 2: Data Cleaning & Preprocessing ===")
    run_preprocessing(cfg)

    logger.info("=== PHASE 3: Feature Engineering ===")
    run_feature_engineering(cfg)

    if not args.skip_eda:
        logger.info("=== PHASE 4: Exploratory Data Analysis ===")
        run_eda(cfg)

    logger.info("=== PHASE 5: RFM-Style Segmentation ===")
    run_rfm_segmentation(cfg=cfg)

    logger.info("=== PHASE 6: K-Means Clustering ===")
    run_kmeans_clustering(cfg=cfg)

    logger.info("=== PHASES 7–9: Comparison, Profiling & Recommendations ===")
    run_comparison_and_profiling(cfg)

    logger.info("=== PHASE 10: Stability & Migration Analysis ===")
    run_stability_analysis(cfg)

    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
