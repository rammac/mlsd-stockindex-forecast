"""
Data validation (T4).

Every check is a small function that looks at one property of the data and
returns a CheckResult (a one-line summary that goes into the
validation_result table) plus a list of DataIssue rows (the exact values
that were flagged, which go into the data_issue table).

Severity decides what happens when a check finds something:
  error   : the data breaks our object model (bad type, duplicate key,
            missing trading day, impossible value). The run stops, because
            training on broken data would make every later result wrong.
  warning : something unusual that cleaning deals with by a fixed rule
            (e.g. the first day has no 10Y yield, so it is dropped).
  info    : reported for the audit trail only. Nothing is changed
            (e.g. the very large but real returns of March 2020).

All thresholds come from config.py and are fixed domain limits, never
statistics of the data, so validation cannot leak future information.
The one exception is the outlier report (robust z-score), which uses the
whole sample but only *reports* days; it never alters them.
"""

import json
import logging
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from src import snapshot

log = logging.getLogger(__name__)


@dataclass
class CheckResult:
    name: str
    layer: str            # raw / aligned / clean / snapshot
    rows_checked: int
    rows_failed: int
    severity: str         # error / warning / info
    note: str = ""

    @property
    def passed(self):
        # Only an error can fail the run. A warning is handled by a fixed
        # cleaning rule, and info is only reported, so both count as passed.
        if self.severity != "error":
            return True
        return self.rows_failed == 0


@dataclass
class DataIssue:
    check_name: str
    series_id: str
    date: str
    field: str
    value: object
    action: str           # kept / nulled / dropped / excluded
    note: str = ""


class ValidationError(Exception):
    """Raised when an error-severity check fails."""


def series_by_id():
    return {series["series_id"]: series for series in config.SERIES}


# ---------------------------------------------------------------------------
# Checks on the raw table (exactly what the APIs returned)
# ---------------------------------------------------------------------------
def check_raw_schema(raw):
    """V1: every date parses, every field is one we asked for, values are numbers."""
    catalogue = series_by_id()
    bad = 0

    parsed_dates = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")
    bad += int(parsed_dates.isna().sum())

    for series_id, rows in raw.groupby("series_id"):
        if series_id not in catalogue:
            bad += len(rows)
            continue
        allowed_fields = catalogue[series_id]["fields"]
        bad += int((~rows["field"].isin(allowed_fields)).sum())

    numbers = pd.to_numeric(raw["value"], errors="coerce")
    not_numeric = numbers.isna() & raw["value"].notna()
    bad += int(not_numeric.sum())

    return CheckResult("V1_raw_schema", "raw", len(raw), bad, "error",
                       "date format, allowed fields, numeric values"), []


def check_raw_duplicates(raw):
    """V2: one row per (series, date, field). The primary key enforces it; we check anyway."""
    duplicates = raw.duplicated(subset=["series_id", "date", "field"]).sum()
    return CheckResult("V2_raw_duplicates", "raw", len(raw), int(duplicates), "error",
                       "key (series_id, date, field)"), []


def check_raw_ranges(raw):
    """V4: prices and levels inside fixed domain limits, volumes not negative."""
    catalogue = series_by_id()
    issues = []
    present = raw[raw["value"].notna()]

    for record in present.itertuples(index=False):
        series = catalogue[record.series_id]
        if record.field == "volume":
            ok = record.value >= 0
            limit_text = ">= 0"
        else:
            low, high = series["valid_range"]
            ok = low <= record.value <= high
            limit_text = "in [%g, %g]" % (low, high)
        if not ok:
            issues.append(DataIssue("V4_raw_ranges", record.series_id, record.date,
                                    record.field, record.value, "kept",
                                    "outside " + limit_text))

    return CheckResult("V4_raw_ranges", "raw", len(present), len(issues), "error",
                       "fixed domain limits from config.SERIES"), issues


def check_raw_missing(raw):
    """V6: count NULLs the sources sent. These are expected (holidays) and never altered."""
    nulls = raw[raw["value"].isna()]
    per_series = nulls.groupby("series_id").size().to_dict()
    note = ", ".join("%s %d" % (key, per_series[key]) for key in sorted(per_series))
    return CheckResult("V6_raw_missing", "raw", len(raw), len(nulls), "info",
                       "NULLs by series: " + (note or "none")), []


def check_zero_volume(raw):
    """V9: zero volume on a day the market was open is a data error, not a quiet day."""
    issues = []
    volumes = raw[(raw["field"] == "volume") & raw["value"].notna()]
    zeros = volumes[volumes["value"] == 0]
    for record in zeros.itertuples(index=False):
        issues.append(DataIssue("V9_zero_volume", record.series_id, record.date,
                                "volume", 0.0, "excluded",
                                "zero volume on a trading day"))
    return CheckResult("V9_zero_volume", "raw", len(volumes), len(issues), "warning",
                       "^GSPC volume is not a model input; SPY volume is used"), issues


def check_snapshot_integrity():
    """V12: committed snapshot files still match their SHA-256 checksums."""
    if not os.path.exists(config.CHECKSUM_FILE):
        return CheckResult("V12_snapshot_checksums", "snapshot", 0, 1, "error",
                           "checksums.json missing"), []

    with open(config.CHECKSUM_FILE) as handle:
        expected = json.load(handle)

    failed = []
    for series_id, digest in sorted(expected.items()):
        path = snapshot.snapshot_path(series_id)
        if not os.path.exists(path) or snapshot.file_sha256(path) != digest:
            failed.append(series_id)

    note = "mismatch: " + ", ".join(failed) if failed else "all files match"
    return CheckResult("V12_snapshot_checksums", "snapshot", len(expected),
                       len(failed), "error", note), []


# ---------------------------------------------------------------------------
# Checks on the aligned daily table (one row per S&P 500 trading day)
# ---------------------------------------------------------------------------
def check_aligned_duplicates(aligned):
    """V2: one row per trading day."""
    duplicates = aligned["date"].duplicated().sum()
    return CheckResult("V2_aligned_duplicates", "aligned", len(aligned),
                       int(duplicates), "error", "key (date)"), []


def check_calendar(aligned):
    """V3: number of trading days per year matches the NYSE calendar."""
    years = aligned["date"].str[:4].astype(int)
    counts = years.value_counts().to_dict()

    wrong_years = []
    for year, expected in config.NYSE_DAYS_PER_YEAR.items():
        actual = counts.get(year, 0)
        if actual != expected:
            wrong_years.append("%d: %d vs %d" % (year, actual, expected))

    dates = pd.to_datetime(aligned["date"])
    longest_gap = int(dates.diff().dt.days.max())
    note = "longest gap %d calendar days" % longest_gap
    if wrong_years:
        note += "; wrong years " + ", ".join(wrong_years)
    return CheckResult("V3_calendar", "aligned", len(aligned), len(wrong_years),
                       "error", note), []


def check_ohlc(aligned):
    """V5: low <= open, close <= high. A break means the row is corrupt."""
    open_ = aligned["gspc_open"]
    close = aligned["gspc_close"]
    high = aligned["gspc_high"]
    low = aligned["gspc_low"]

    broken = ((low > open_) | (low > close) | (high < open_) | (high < close)
              | (low > high))
    issues = []
    for record in aligned[broken].itertuples(index=False):
        issues.append(DataIssue("V5_ohlc_order", "GSPC", record.date, "ohlc",
                                record.gspc_close, "dropped",
                                "low/high do not bracket open/close"))
    return CheckResult("V5_ohlc_order", "aligned", len(aligned), len(issues),
                       "warning", "rows breaking the order are dropped"), issues


def check_aligned_missing(aligned):
    """V7: model inputs still empty after the as-of join."""
    issues = []
    input_columns = ["gspc_close", "spy_adjclose", "spy_volume",
                     "vix_close", "dgs10_yield"]
    for column in input_columns:
        series_id = column.split("_")[0].upper()
        for record in aligned[aligned[column].isna()].itertuples(index=False):
            issues.append(DataIssue("V7_aligned_missing", series_id, record.date,
                                    column, None, "dropped",
                                    "no value within %d days" % config.MAX_STALE_DAYS))
    return CheckResult("V7_aligned_missing", "aligned", len(aligned), len(issues),
                       "warning", "days with a missing input are dropped"), issues


def check_staleness(aligned):
    """V8: how old the carried 10Y value is. Never above MAX_STALE_DAYS by construction."""
    ages = aligned["dgs10_yield_age_days"].dropna().astype(int)
    distribution = ages.value_counts().sort_index().to_dict()
    too_old = int((ages > config.MAX_STALE_DAYS).sum())
    note = "10Y age in days: " + ", ".join("%d: %d" % (age, count)
                                           for age, count in distribution.items())
    return CheckResult("V8_staleness", "aligned", len(ages), too_old, "warning", note), []


def log_returns(prices):
    """Daily log-returns, computed in float64 (see design doc, section 4)."""
    values = prices.astype("float64")
    return np.log(values).diff()


def check_return_outliers(aligned):
    """
    V10: report very large daily moves using a robust z-score
    (distance from the median in units of 1.4826 x MAD). The MAD is used
    instead of the standard deviation because the crash days themselves
    would inflate the standard deviation and hide each other.
    Days are only reported, never changed.
    """
    returns = log_returns(aligned["gspc_close"])
    median = returns.median()
    mad = (returns - median).abs().median() * 1.4826
    robust_z = (returns - median) / mad

    flagged = aligned[robust_z.abs() > config.OUTLIER_ROBUST_Z]
    issues = []
    for index, record in zip(flagged.index, flagged.itertuples(index=False)):
        issues.append(DataIssue("V10_return_outliers", "GSPC", record.date,
                                "log_return", float(returns[index]), "kept",
                                "robust z = %.1f" % robust_z[index]))
    return CheckResult("V10_return_outliers", "aligned", int(returns.notna().sum()),
                       len(issues), "info",
                       "robust z > %g; kept as real market moves" % config.OUTLIER_ROBUST_Z), issues


def check_cross_source(aligned):
    """
    V11: ^GSPC and SPY should move together. A large gap between their daily
    returns on the same day points to a bad price in one of them.
    """
    gspc = log_returns(aligned["gspc_close"])
    spy = log_returns(aligned["spy_adjclose"])
    gap = (gspc - spy).abs()

    correlation = gspc.corr(spy)
    small_gaps = int((gap > 0.005).sum())
    flagged = aligned[gap > config.MAX_RETURN_MISMATCH]

    issues = []
    for index, record in zip(flagged.index, flagged.itertuples(index=False)):
        issues.append(DataIssue("V11_cross_source", "GSPC", record.date,
                                "log_return", float(gspc[index]), "kept",
                                "SPY return %.4f" % spy[index]))
    note = "corr %.4f; %d days differ by > 0.5%%; max gap %.2f%%" % (
        correlation, small_gaps, 100 * gap.max())
    return CheckResult("V11_cross_source", "aligned", int(gap.notna().sum()),
                       len(issues), "warning", note), issues


# ---------------------------------------------------------------------------
# Checks on the clean table (what the model is allowed to see)
# ---------------------------------------------------------------------------
def check_clean_complete(clean):
    """V13: no NULLs and no duplicate dates are left after cleaning."""
    value_columns = [name for name in clean.columns if name != "quality_flags"]
    empty_cells = int(clean[value_columns].isna().sum().sum())
    duplicates = int(clean["date"].duplicated().sum())
    note = "%d empty cells, %d duplicate dates" % (empty_cells, duplicates)
    return CheckResult("V13_clean_complete", "clean", len(clean),
                       empty_cells + duplicates, "error", note), []


# ---------------------------------------------------------------------------
# Running the checks
# ---------------------------------------------------------------------------
def run_checks(checks):
    """
    Run a list of (function, argument) pairs. Log one line per check,
    collect all results and issues, then stop if any error-level check failed.
    """
    results = []
    issues = []
    for check_function, data in checks:
        if data is None:
            result, found = check_function()
        else:
            result, found = check_function(data)
        results.append(result)
        issues.extend(found)

        if not result.passed:
            status = "FAIL"
        elif result.rows_failed > 0:
            status = result.severity      # "warning" or "info": handled or reported
        else:
            status = "ok"
        log.info("  %-24s %-7s %5d/%-5d %s", result.name, status,
                 result.rows_failed, result.rows_checked, result.note)

    failed = [result.name for result in results
              if result.severity == "error" and not result.passed]
    return results, issues, failed


def validate_raw_and_aligned(raw, aligned):
    """All checks that run before cleaning (raw layer, snapshot, aligned layer)."""
    checks = [
        (check_raw_schema, raw),
        (check_raw_duplicates, raw),
        (check_raw_ranges, raw),
        (check_raw_missing, raw),
        (check_zero_volume, raw),
        (check_snapshot_integrity, None),
        (check_aligned_duplicates, aligned),
        (check_calendar, aligned),
        (check_ohlc, aligned),
        (check_aligned_missing, aligned),
        (check_staleness, aligned),
        (check_return_outliers, aligned),
        (check_cross_source, aligned),
    ]
    return run_checks(checks)


def validate_clean(clean):
    return run_checks([(check_clean_complete, clean)])


def save_report_csv(results, path):
    """Write the check summary as a CSV, used for the report's validation table."""
    rows = []
    for result in results:
        rows.append({
            "check": result.name,
            "layer": result.layer,
            "severity": result.severity,
            "rows_checked": result.rows_checked,
            "rows_failed": result.rows_failed,
            "passed": result.passed,
            "note": result.note,
        })
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
