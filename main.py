"""
Single entry point for the whole pipeline.

    python main.py                    run everything
    python main.py --refresh-snapshot also rewrite the committed snapshot

Stages implemented so far:
    1. Acquisition (cache-first, with snapshot fallback)   -> src/acquisition.py
    2. Alignment of all sources onto S&P trading days      -> src/alignment.py
    3. Validation of raw and aligned data                  -> src/data_validation.py
    4. Cleaning into the model-ready daily table           -> src/cleaning.py
    5. Exploration plots                                   -> src/eda_plots.py
    6. Features and labels (feature_daily)                 -> src/features.py
    7. Walk-forward folds and per-fold datasets            -> src/splits.py, src/dataset.py
       plus T5 plots                                       -> src/dataset_plots.py
   7b. Feature analysis on training rows (T7, Part A)      -> src/feature_analysis.py
       plus T7 plots                                       -> src/feature_plots.py
    8. Baselines through the backtest and label metrics    -> src/baselines.py, src/backtest.py,
       (evaluation harness that T8 reuses for the model)      src/metrics.py, src/significance.py,
                                                              src/evaluation.py
       plus T6 plots                                       -> src/policy_plots.py
Later stages (model training) will be added here.
"""

import argparse
import logging
import os
import random
from datetime import datetime, timezone

import numpy as np

import config
from src import data_validation, evaluation, snapshot
from src.acquisition import DataAcquirer
from src.alignment import build_daily_aligned
from src.cleaning import build_clean_daily
from src.database import MarketDatabase
from src.dataset import build_all_fold_datasets
from src.dataset_plots import make_dataset_plots
from src.eda_plots import make_all_plots
from src.feature_analysis import run_feature_analysis
from src.feature_plots import make_feature_plots
from src.features import build_feature_daily
from src.policy_plots import make_policy_plots
from src.splits import check_no_overlap, fold_summary, make_walk_forward_folds

SEED = 42


def set_seeds(seed):
    """Fix every random number generator we use, for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def setup_logging():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")


def parse_arguments():
    parser = argparse.ArgumentParser(description="DAPS S&P 500 trading pipeline")
    parser.add_argument("--refresh-snapshot", action="store_true",
                        help="rewrite data/snapshot/ from the database (maintainer only)")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    setup_logging()
    set_seeds(SEED)

    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    database = MarketDatabase(config.DB_PATH)

    try:
        if database.check_schema_version(config.SCHEMA_VERSION):
            logging.info("Schema changed: derived tables dropped and will be rebuilt")
        database.save_catalog(config.SERIES)

        # Stage 1: acquisition (T3)
        DataAcquirer(database, run_id).run()

        if arguments.refresh_snapshot:
            logging.info("Refreshing committed snapshot")
            snapshot.write_snapshot(database)

        # Stage 2: align the sources onto one daily table
        aligned = build_daily_aligned(database, config.START_DATE, config.END_DATE)
        database.save_table("daily_aligned", aligned)
        logging.info("Saved table 'daily_aligned' to %s", config.DB_PATH)

        # Stage 3: validate raw and aligned data (T4)
        logging.info("Validation")
        raw = database.load_all_raw()
        results, issues, failed = data_validation.validate_raw_and_aligned(raw, aligned)

        # Stage 4: clean table, then validate it too
        clean = build_clean_daily(aligned, issues)
        clean_results, clean_issues, clean_failed = data_validation.validate_clean(clean)
        results += clean_results
        issues += clean_issues
        failed += clean_failed

        database.save_check_results(run_id, results)
        database.save_issues(run_id, issues)
        report_path = os.path.join(config.OUTPUT_DIR, "validation_report.csv")
        data_validation.save_report_csv(results, report_path)
        logging.info("Validation: %d checks, %d issues logged, report at %s",
                     len(results), len(issues), report_path)
        if failed:
            raise data_validation.ValidationError(
                "error-level checks failed: " + ", ".join(failed))

        database.save_table("clean_daily", clean)
        logging.info("Saved table 'clean_daily' (%d rows)", len(clean))

        # Stage 5: exploration plots
        make_all_plots(raw, aligned, issues)

        # Stage 6: features and labels (T5). Nothing fitted, same for every fold.
        feature_daily = build_feature_daily(clean)
        database.save_table("feature_daily", feature_daily)

        # Stage 7: walk-forward folds, then per-fold scaling and windows (T5).
        folds = make_walk_forward_folds(feature_daily["date"])
        check_no_overlap(folds)
        splits = fold_summary(folds, feature_daily)
        database.save_table("fold_split", splits)
        splits.to_csv(os.path.join(config.OUTPUT_DIR, "dataset_summary.csv"), index=False)

        logging.info("Building per-fold datasets")
        fold_datasets, scaler_params = build_all_fold_datasets(feature_daily, folds)
        database.save_table("scaler_params", scaler_params)
        make_dataset_plots(feature_daily, clean, folds, fold_datasets)
        # fold_datasets is what the training stage (T8) will use.

        # Stage 7b: feature analysis (T7, Part A). Training rows only.
        logging.info("Feature analysis on each fold's training rows")
        correlation, eigen, relevance = run_feature_analysis(feature_daily, folds)
        database.save_table("feature_correlation", correlation)
        database.save_table("feature_eigen", eigen)
        database.save_table("feature_relevance", relevance)
        relevance.to_csv(os.path.join(config.OUTPUT_DIR, "feature_relevance.csv"), index=False)
        make_feature_plots(correlation, eigen, relevance)

        # Stage 8: baselines through the backtest and the label metrics (T6).
        logging.info("Evaluating baselines on the test years")
        by_year, daily_returns = evaluation.evaluate_baselines(feature_daily, folds)
        evaluation.check_baseline_sanity(by_year)
        evaluation.log_headline(by_year)
        database.save_table("baseline_result", by_year)
        by_year.to_csv(os.path.join(config.OUTPUT_DIR, "baselines_by_year.csv"), index=False)
        pooled = evaluation.pool_baselines(daily_returns, config.COST_BPS)
        pooled.to_csv(os.path.join(config.OUTPUT_DIR, "baselines_pooled.csv"), index=False)
        make_policy_plots()
    finally:
        database.close()


if __name__ == "__main__":
    main()
