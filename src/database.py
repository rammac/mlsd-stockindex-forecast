"""
Local storage for raw market data.

We use SQLite because it ships with Python (no server to install or keep
running), the whole database is one file, and the data is small (about
20,000 rows). The full justification belongs to T4 of the report.

Two tables:
  raw_observation : every value exactly as it arrived from the API,
                    one row per (series, date, field). "Long" format, so
                    adding a new series never changes the table layout.
  ingest_log      : one row per acquisition attempt, so every number in
                    the database can be traced back to when and how it
                    was fetched.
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

    def load_raw_long(self, series_id):
        """All stored rows for one series in long format (used for snapshots)."""
        query = """
            SELECT date, field, value FROM raw_observation
            WHERE series_id = ? ORDER BY date, field
        """
        return pd.read_sql_query(query, self.connection, params=(series_id,))
