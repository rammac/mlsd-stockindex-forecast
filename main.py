"""
Single entry point for the whole pipeline.

    python main.py                    run everything
    python main.py --refresh-snapshot also rewrite the committed snapshot

Stages implemented so far:
    1. Acquisition (cache-first, with snapshot fallback)   -> src/acquisition.py
    2. Alignment of all sources onto S&P trading days      -> src/alignment.py
Later stages (validation, features, training, evaluation) will be added here.
"""

import argparse
import logging
import os
import random
from datetime import datetime, timezone

import numpy as np

import config
from src import snapshot
from src.acquisition import DataAcquirer
from src.alignment import build_daily_aligned
from src.database import MarketDatabase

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
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    database = MarketDatabase(config.DB_PATH)

    try:
        # Stage 1: acquisition (T3)
        DataAcquirer(database, run_id).run()

        if arguments.refresh_snapshot:
            logging.info("Refreshing committed snapshot")
            snapshot.write_snapshot(database)

        # Stage 2: align the sources onto one daily table
        aligned = build_daily_aligned(database, config.START_DATE, config.END_DATE)
        database.save_table("daily_aligned", aligned)
        logging.info("Saved table 'daily_aligned' to %s", config.DB_PATH)
    finally:
        database.close()


if __name__ == "__main__":
    main()
