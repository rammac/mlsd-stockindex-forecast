"""
Cache-first data acquisition (T3).

For each series in config.SERIES:
  1. Ask the database which date range we already hold.
  2. Work out the missing range(s). If nothing is missing, make no network call.
  3. Download only the missing range from the right API.
  4. If the download fails, fall back to the committed snapshot.
  5. Store the rows and write one line to the ingest log.

Because the time window is fixed and historical, the first run downloads
everything and every later run reads from the database with zero API calls.
If END_DATE is moved forward later, only the new days are fetched, which is
how the same code would support regular incremental ingestion.
"""

import logging
import time
from datetime import datetime, timedelta

import config
from src import snapshot
from src.sources import DataSourceError, FredClient, YahooClient

log = logging.getLogger(__name__)


def shift_date(date_text, days):
    moment = datetime.strptime(date_text, "%Y-%m-%d") + timedelta(days=days)
    return moment.strftime("%Y-%m-%d")


def missing_ranges(wanted_start, wanted_end, have_start, have_end):
    """
    Compare the range we want with the range we already have and return
    the gaps as a list of (start, end) pairs.

    Example: want 2020-01-01..2025-12-31, have 2020-01-01..2024-12-31
             -> [("2025-01-01", "2025-12-31")]
    """
    if have_start is None:
        return [(wanted_start, wanted_end)]

    gaps = []
    if wanted_start < have_start:
        gaps.append((wanted_start, shift_date(have_start, -1)))
    if wanted_end > have_end:
        gaps.append((shift_date(have_end, 1), wanted_end))
    return gaps


class DataAcquirer:
    """Runs the cache-first acquisition for every series in the catalogue."""

    def __init__(self, database, run_id):
        self.database = database
        self.run_id = run_id
        self.clients = {"yahoo": YahooClient(), "fred": FredClient()}

    def network_calls(self):
        return sum(client.request_count for client in self.clients.values())

    def run(self, start_date=config.START_DATE, end_date=config.END_DATE):
        started = time.perf_counter()
        log.info("Acquisition %s..%s", start_date, end_date)

        for series in config.SERIES:
            self.acquire_series(series, start_date, end_date)

        seconds = time.perf_counter() - started
        log.info("Acquisition finished in %.2fs with %d network call(s)",
                 seconds, self.network_calls())
        return {"seconds": seconds, "network_calls": self.network_calls()}

    def acquire_series(self, series, start_date, end_date):
        series_id = series["series_id"]
        have_start, have_end = self.database.covered_range(series_id)
        gaps = missing_ranges(start_date, end_date, have_start, have_end)

        if not gaps:
            log.info("  %-6s cache hit (%s..%s), no download needed",
                     series_id, have_start, have_end)
            return

        for gap_start, gap_end in gaps:
            self.fill_gap(series, gap_start, gap_end)

    def fill_gap(self, series, gap_start, gap_end):
        series_id = series["series_id"]
        source = series["source"]
        client = self.clients[source]

        try:
            frame = client.fetch(series["symbol"], series["fields"], gap_start, gap_end)
            status, message = "api", ""
        except DataSourceError as error:
            log.warning("  %-6s download failed (%s), trying snapshot", series_id, error)
            try:
                frame = snapshot.read_snapshot(series_id, gap_start, gap_end)
                status, message = "snapshot", "api failed: %s" % error
            except (FileNotFoundError, ValueError) as snapshot_error:
                self.database.log_ingest(self.run_id, series_id, source,
                                         gap_start, gap_end, 0, "failed",
                                         "%s; %s" % (error, snapshot_error))
                raise RuntimeError("cannot acquire %s: %s; %s"
                                   % (series_id, error, snapshot_error))

        rows = self.database.save_observations(series_id, source, frame)
        self.database.log_ingest(self.run_id, series_id, source,
                                 gap_start, gap_end, rows, status, message)
        log.info("  %-6s %s..%s  %5d rows from %s",
                 series_id, gap_start, gap_end, rows, status)
