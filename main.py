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
Later stages (features, training, evaluation) will be added here.
"""

import argparse
import logging
import os
import random
from datetime import datetime, timezone

import numpy as np

import config
from src import data_validation, snapshot
from src.acquisition import DataAcquirer
from src.alignment import build_daily_aligned
from src.cleaning import build_clean_daily
from src.database import MarketDatabase
from src.eda_plots import make_all_plots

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
    finally:
        database.close()


if __name__ == "__main__":
    main()
