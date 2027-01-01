"""
Single entry point for the whole pipeline.

    python main.py                    run everything (about 6 minutes on one CPU core)
    python main.py --ablation         also run the retraining studies (about 10 more minutes):
                                      T7 group ablation and the label k sensitivity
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
    9. Training of the LSTM, the transformer ablation and   -> src/models.py, src/training.py,
       the logistic baseline (4 folds x 5 seeds), scored       src/model_evaluation.py
       on the test years by the T6 harness, significance
   10. Feature impact and learned representation (T7,      -> src/feature_impact.py,
       Parts B and C); --ablation retraining studies          src/representation.py
   11. Inference checks: NumPy streaming == PyTorch, int8   -> src/inference.py
       decisions, Python latency, weight export for the
       optional C++ extension (extension/, never run here)
       plus T8 and T7 plots                                -> src/model_plots.py
"""

import argparse
import logging
import os
import random
import time
from datetime import datetime, timezone

import numpy as np
import torch

import config
from src import data_validation, evaluation, feature_impact, inference, model_evaluation, snapshot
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
from src.model_plots import make_model_plots, plot_inference
from src.policy_plots import make_policy_plots
from src.representation import run_representation
from src.splits import check_no_overlap, fold_summary, make_walk_forward_folds
from src.training import check_determinism, set_torch_determinism

SEED = 42


def set_seeds(seed):
    """
    Fix every random number generator we use, for reproducibility.
    Each training run also sets its own seed (src/training.py).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_logging():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")


def parse_arguments():
    parser = argparse.ArgumentParser(description="DAPS S&P 500 trading pipeline")
    parser.add_argument("--refresh-snapshot", action="store_true",
                        help="rewrite data/snapshot/ from the database (maintainer only)")
    parser.add_argument("--ablation", action="store_true",
                        help="also retrain for the T7 group ablation and the label k "
                             "sensitivity (about 10 more minutes)")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    setup_logging()
    set_seeds(SEED)
    set_torch_determinism()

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

        # Stage 9: train the models and score them on the test years (T8).
        logging.info("Training: %s x %d folds x %d seeds (one CPU thread, 15-minute cap per run)",
                     ", ".join(config.MODEL_NAMES), len(fold_datasets), len(config.SEEDS))
        check_determinism(fold_datasets[0])
        training_start = time.perf_counter()
        results, runs, curves = model_evaluation.train_all_models(
            fold_datasets, config.MODEL_NAMES, config.SEEDS)
        logging.info("All training finished in %.1f minutes (brief limit: 15 minutes per run)",
                     (time.perf_counter() - training_start) / 60)
        model_evaluation.save_models(results)
        database.save_table("training_run", runs)
        database.save_table("training_curve", curves)

        logging.info("Scoring the models on the test years")
        model_by_year, run_scores, model_daily, predictions = model_evaluation.score_models(
            results, fold_datasets, config.MODEL_NAMES, config.SEEDS)
        database.save_table("model_result", model_by_year)
        database.save_table("model_prediction", predictions)
        model_by_year.to_csv(os.path.join(config.OUTPUT_DIR, "models_by_year.csv"), index=False)
        all_daily = dict(daily_returns)
        all_daily.update(model_daily)
        model_pooled = evaluation.pool_baselines(all_daily, config.COST_BPS, names=config.MODEL_NAMES)
        model_pooled.to_csv(os.path.join(config.OUTPUT_DIR, "models_pooled.csv"), index=False)
        model_evaluation.log_model_headline(model_pooled, run_scores, config.MODEL_NAMES)

        tests = model_evaluation.significance_table(run_scores, by_year, config.MODEL_NAMES)
        database.save_table("model_significance", tests)
        tests.to_csv(os.path.join(config.OUTPUT_DIR, "model_significance.csv"), index=False)
        streaming = model_evaluation.streaming_table(results, fold_datasets, config.SEEDS)
        database.save_table("streaming_check", streaming)

        # Stage 10: what drives the predictions (T7 Parts B and C).
        logging.info("Feature impact (permutation and occlusion, LSTM)")
        importance = feature_impact.run_feature_impact(results, fold_datasets, config.SEEDS)
        database.save_table("feature_importance", importance)
        logging.info("Learned representation (LSTM last hidden state)")
        stats, probes, projection = run_representation(results, fold_datasets, config.SEEDS)
        database.save_table("representation_stats", stats)
        database.save_table("representation_probe", probes)

        if arguments.ablation:
            logging.info("Ablation: retraining the LSTM without each feature group (%d seeds)",
                         len(config.ABLATION_SEEDS))
            ablation, decisions = feature_impact.run_group_ablation(fold_datasets, results)
            database.save_table("group_ablation", ablation)
            decisions.to_csv(os.path.join(config.OUTPUT_DIR, "group_ablation_rule.csv"), index=False)
            logging.info("Label k sensitivity: retraining with k = %s",
                         ", ".join(str(k) for k in config.LABEL_K_SENSITIVITY))
            sensitivity = feature_impact.run_label_k_sensitivity(
                clean, feature_daily, results, fold_datasets)
            database.save_table("label_k_sensitivity", sensitivity)
            sensitivity.to_csv(os.path.join(config.OUTPUT_DIR, "label_k_sensitivity.csv"), index=False)
        # A normal run still draws the ablation bars if an earlier --ablation run stored them.
        ablation = database.load_table("group_ablation") if database.has_table("group_ablation") else None

        make_model_plots(curves, runs, model_by_year, by_year, all_daily, fold_datasets,
                         predictions, importance, projection, ablation)

        # Stage 11: inference checks (T8, D9). Python only; the C++ numbers come
        # from results committed under extension/results/, never compiled here.
        logging.info("Inference checks (LSTM, streaming one day at a time)")
        parity, int8_check, python_latency = inference.run_inference_checks(
            results, fold_datasets, config.SEEDS)
        database.save_table("inference_parity", parity)
        database.save_table("inference_int8", int8_check)
        database.save_table("inference_latency", python_latency)
        int8_check.to_csv(os.path.join(config.OUTPUT_DIR, "inference_int8.csv"), index=False)
        python_latency.to_csv(os.path.join(config.OUTPUT_DIR, "inference_latency_python.csv"), index=False)
        cpp_latency, sweep, machines = inference.read_extension_results()
        if cpp_latency is not None:
            cpp_latency.to_csv(os.path.join(config.OUTPUT_DIR, "inference_latency_cpp.csv"), index=False)
        plot_inference(python_latency, cpp_latency, sweep, machines)
    finally:
        database.close()


if __name__ == "__main__":
    main()
