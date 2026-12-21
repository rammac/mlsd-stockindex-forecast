"""
Local storage for raw market data.

We use SQLite because it ships with Python (no server to install or keep
running), the whole database is one file, and the data is small (about
20,000 rows). The full justification belongs to T4 of the report.

Tables written by acquisition (T3):
  raw_observation : every value exactly as it arrived from the API,
                    one row per (series, date, field). "Long" format, so
                    adding a new series never changes the table layout.
                    Never modified after it is written.
  ingest_log      : one row per acquisition attempt, so every number in
                    the database can be traced back to when and how it
                    was fetched.

Tables written by validation and cleaning (T4):
  series_catalog    : provenance, unit, role and valid range of each series,
                      so the database describes itself.
  validation_result : one row per check per run (passed or not).
  data_issue        : one row per flagged value, with the action taken.
  schema_info       : the schema version the derived tables were built with.

Tables written by dataset assembly (T5):
  feature_daily   : one row per trading day: the 9 unscaled features, the
                    volatility sigma, the forward return and the label.
                    Nothing in it is fitted, so it is the same for every fold.
  fold_split      : one row per fold and split (train / validation / test):
                    dates, number of data points, class shares, purge, embargo.
  scaler_params   : one row per fold and feature: the median and IQR
                    (Interquartile Range) fitted on that fold's training rows.

Tables written by feature analysis (T7, Part A), from training rows only:
  feature_correlation : fold, feature pair, Spearman rank correlation.
  feature_eigen       : fold, principal component, eigenvalue, cumulative share.
  feature_relevance   : fold, feature: VIF (Variance Inflation Factor), rank
                        correlation with the scaled forward return, mutual
                        information with the label and its permutation p-value.

Derived tables (daily_aligned, clean_daily and the T5 tables) are rebuilt
from the raw table on every run, so they are never stale.
"""

import sqlite3
from datetime import datetime, timezone

import pandas as pd


CREATE_RAW_TABLE = """
CREATE TABLE IF NOT EXISTS raw_observation (
    series_id  TEXT NOT NULL,
    source     TEXT NOT NULL,
    date       TEXT NOT NULL,      -- ISO date, e.g. 2020-01-02
    field      TEXT NOT NULL,      -- e.g. close, volume, yield
    value      REAL,               -- NULL when the source reported no value
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (series_id, date, field)
)
"""

CREATE_LOG_TABLE = """
CREATE TABLE IF NOT EXISTS ingest_log (
    log_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    series_id   TEXT NOT NULL,
    source      TEXT NOT NULL,
    req_start   TEXT NOT NULL,
    req_end     TEXT NOT NULL,
    rows_added  INTEGER NOT NULL,
    status      TEXT NOT NULL,     -- api / snapshot / failed
    message     TEXT,
    logged_at   TEXT NOT NULL
)
"""


CREATE_CATALOG_TABLE = """
CREATE TABLE IF NOT EXISTS series_catalog (
    series_id    TEXT PRIMARY KEY,
    source       TEXT NOT NULL,
    symbol       TEXT NOT NULL,
    fields       TEXT NOT NULL,     -- comma separated
    unit         TEXT NOT NULL,
    valid_low    REAL NOT NULL,
    valid_high   REAL NOT NULL,
    role         TEXT NOT NULL
)
"""

CREATE_VALIDATION_TABLE = """
CREATE TABLE IF NOT EXISTS validation_result (
    run_id       TEXT NOT NULL,
    check_name   TEXT NOT NULL,
    layer        TEXT NOT NULL,     -- raw / aligned / clean / snapshot
    rows_checked INTEGER NOT NULL,
    rows_failed  INTEGER NOT NULL,
    severity     TEXT NOT NULL,     -- error / warning / info
    passed       INTEGER NOT NULL,  -- 1 or 0
    note         TEXT,
    checked_at   TEXT NOT NULL,
    PRIMARY KEY (run_id, check_name)
)
"""

CREATE_ISSUE_TABLE = """
CREATE TABLE IF NOT EXISTS data_issue (
    run_id      TEXT NOT NULL,
    check_name  TEXT NOT NULL,
    series_id   TEXT NOT NULL,
    date        TEXT NOT NULL,
    field       TEXT NOT NULL,
    value       REAL,
    action      TEXT NOT NULL,      -- kept / nulled / dropped / excluded
    note        TEXT
)
"""

CREATE_SCHEMA_TABLE = """
CREATE TABLE IF NOT EXISTS schema_info (
    schema_version INTEGER NOT NULL,
    updated_at     TEXT NOT NULL
)
"""

DERIVED_TABLES = ["daily_aligned", "clean_daily",
                  "feature_daily", "fold_split", "scaler_params",
                  "feature_correlation", "feature_eigen", "feature_relevance",
                  "baseline_result", "training_run", "training_curve", "model_result",
                  "model_significance", "model_prediction", "streaming_check",
                  "feature_importance", "representation_stats", "representation_probe",
                  "group_ablation", "label_k_sensitivity",
                  "inference_parity", "inference_int8", "inference_latency"]


def now_utc():
    """Current time as an ISO string, used for audit columns."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MarketDatabase:
    """Small wrapper around one SQLite file."""

    def __init__(self, db_path):
        self.db_path = db_path
        self.connection = sqlite3.connect(db_path)
        self.connection.execute(CREATE_RAW_TABLE)
        self.connection.execute(CREATE_LOG_TABLE)
        self.connection.execute(CREATE_CATALOG_TABLE)
        self.connection.execute(CREATE_VALIDATION_TABLE)
        self.connection.execute(CREATE_ISSUE_TABLE)
        self.connection.execute(CREATE_SCHEMA_TABLE)
        self.connection.commit()

    def close(self):
        self.connection.close()

    # ------------------------------------------------------------------
    # Cache check
    # ------------------------------------------------------------------
    def covered_range(self, series_id):
        """
        Return (first_date, last_date) that earlier successful runs already
        requested for this series, or (None, None) if we have nothing yet.

        We look at what was *requested*, not at the first and last rows,
        because a request for 2020-01-01 legitimately returns 2020-01-02 as
        its first trading day. Comparing with the rows would make us
        re-download forever.
        """
        query = """
            SELECT MIN(req_start), MAX(req_end)
            FROM ingest_log
            WHERE series_id = ? AND status IN ('api', 'snapshot')
        """
        row = self.connection.execute(query, (series_id,)).fetchone()
        return row[0], row[1]

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------
    def save_observations(self, series_id, source, frame):
        """
        Insert rows from a DataFrame with columns: date, field, value.

        INSERT OR REPLACE makes this idempotent: running the pipeline twice
        never creates duplicate rows, because (series_id, date, field) is
        the primary key.
        """
        fetched_at = now_utc()
        rows = []
        for record in frame.itertuples(index=False):
            value = None if pd.isna(record.value) else float(record.value)
            rows.append((series_id, source, record.date, record.field, value, fetched_at))

        self.connection.executemany(
            "INSERT OR REPLACE INTO raw_observation VALUES (?, ?, ?, ?, ?, ?)", rows
        )
        self.connection.commit()
        return len(rows)

    def log_ingest(self, run_id, series_id, source, req_start, req_end,
                   rows_added, status, message=""):
        self.connection.execute(
            """
            INSERT INTO ingest_log
                (run_id, series_id, source, req_start, req_end,
                 rows_added, status, message, logged_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, series_id, source, req_start, req_end,
             rows_added, status, message, now_utc()),
        )
        self.connection.commit()

    def save_table(self, table_name, frame):
        """Store a derived table (e.g. the aligned daily view), replacing it."""
        frame.to_sql(table_name, self.connection, if_exists="replace", index=False)

    def check_schema_version(self, code_version):
        """
        If the derived tables were built by an older version of the code,
        drop them so they are rebuilt. Raw data is always kept.
        Returns True when tables were dropped.
        """
        row = self.connection.execute(
            "SELECT schema_version FROM schema_info").fetchone()
        stored_version = row[0] if row else None
        if stored_version == code_version:
            return False

        for table in DERIVED_TABLES:
            self.connection.execute("DROP TABLE IF EXISTS " + table)
        self.connection.execute("DELETE FROM schema_info")
        self.connection.execute("INSERT INTO schema_info VALUES (?, ?)",
                                (code_version, now_utc()))
        self.connection.commit()
        return stored_version is not None

    def save_catalog(self, series_list):
        """Rewrite series_catalog from the list in config.SERIES."""
        rows = []
        for series in series_list:
            low, high = series["valid_range"]
            rows.append((series["series_id"], series["source"], series["symbol"],
                         ",".join(series["fields"]), series["unit"],
                         low, high, series["role"]))
        self.connection.execute("DELETE FROM series_catalog")
        self.connection.executemany(
            "INSERT INTO series_catalog VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        self.connection.commit()

    def save_check_results(self, run_id, results):
        """Store a list of CheckResult objects (see src/data_validation.py)."""
        checked_at = now_utc()
        rows = []
        for result in results:
            rows.append((run_id, result.name, result.layer, result.rows_checked,
                         result.rows_failed, result.severity, int(result.passed),
                         result.note, checked_at))
        self.connection.executemany(
            "INSERT OR REPLACE INTO validation_result VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows)
        self.connection.commit()

    def save_issues(self, run_id, issues):
        """
        Store a list of DataIssue objects. Issues from an earlier attempt of
        the same run are replaced, so the table never holds duplicates.
        """
        self.connection.execute("DELETE FROM data_issue WHERE run_id = ?", (run_id,))
        rows = []
        for issue in issues:
            value = None if issue.value is None or pd.isna(issue.value) else float(issue.value)
            rows.append((run_id, issue.check_name, issue.series_id, issue.date,
                         issue.field, value, issue.action, issue.note))
        self.connection.executemany(
            "INSERT INTO data_issue VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        self.connection.commit()

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------
    def load_series(self, series_id, start_date, end_date):
        """
        Return one series as a "wide" DataFrame: one row per date,
        one column per field.
        """
        query = """
            SELECT date, field, value
            FROM raw_observation
            WHERE series_id = ? AND date BETWEEN ? AND ?
            ORDER BY date
        """
        long_frame = pd.read_sql_query(query, self.connection,
                                       params=(series_id, start_date, end_date))
        if long_frame.empty:
            return pd.DataFrame()

        wide = long_frame.pivot(index="date", columns="field", values="value")
        wide.index = pd.to_datetime(wide.index)
        wide.columns.name = None
        return wide.sort_index()

    def has_table(self, table_name):
        """True if the table exists (the --ablation tables only exist after an ablation run)."""
        row = self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,)).fetchone()
        return row is not None

    def load_table(self, table_name):
        """Read a whole derived table back as a DataFrame."""
        return pd.read_sql_query("SELECT * FROM " + table_name, self.connection)

    def load_all_raw(self):
        """Every raw row of every series, in long format (for validation)."""
        query = """
            SELECT series_id, source, date, field, value
            FROM raw_observation
            ORDER BY series_id, date, field
        """
        return pd.read_sql_query(query, self.connection)

    def load_raw_long(self, series_id):
        """All stored rows for one series in long format (used for snapshots)."""
        query = """
            SELECT date, field, value FROM raw_observation
            WHERE series_id = ? ORDER BY date, field
        """
        return pd.read_sql_query(query, self.connection, params=(series_id,))
