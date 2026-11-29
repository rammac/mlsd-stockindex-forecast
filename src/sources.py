"""
Clients for the two free data APIs.

Both clients return the same shape: a DataFrame with columns
    date  (ISO string), field (str), value (float or NaN)
so the rest of the pipeline never needs to know which API a series came from.

Yahoo Finance
    We call Yahoo's public chart endpoint directly with `requests`.
    This is the same endpoint the popular `yfinance` library uses
    internally. Calling it ourselves keeps one less dependency and lets us
    show exactly how we interact with the interface. It is unofficial and
    undocumented, so we retry on failure and keep a frozen snapshot as a
    fallback (see acquisition.py).

FRED (Federal Reserve Bank of St. Louis)
    The official FRED API needs a personal API key, which the autograder
    would not have (and keys must never be committed to GitHub). FRED also
    serves every series as a plain CSV download that needs no key, so we
    use that.
"""

import io
import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

import config

log = logging.getLogger(__name__)

YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# Each site is picky about the User-Agent header in a different way:
#   Yahoo rejects requests that do not look like a browser,
#   FRED silently stalls requests with an unfamiliar User-Agent, but
#   answers the default one that `requests` sends.
# So each client sends its own header (found by testing, Nov 2026).
YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0"}
FRED_HEADERS = {}      # keep the requests default


class DataSourceError(Exception):
    """Raised when an API cannot give us usable data after all retries."""


def get_with_retry(url, params, headers):
    """
    HTTP GET with a timeout and exponential backoff.

    Retries on connection problems, timeouts, HTTP 429 (rate limited) and
    5xx server errors. Gives up immediately on other 4xx errors, because
    retrying a bad request will not fix it.
    """
    wait = config.BACKOFF_SECONDS
    last_error = None

    for attempt in range(1, config.MAX_ATTEMPTS + 1):
        try:
            response = requests.get(url, params=params, headers=headers,
                                    timeout=config.REQUEST_TIMEOUT_SECONDS)
            if response.status_code == 200:
                return response
            if response.status_code == 429 or response.status_code >= 500:
                last_error = "HTTP %d" % response.status_code
            else:
                raise DataSourceError("HTTP %d from %s" % (response.status_code, url))
        except requests.RequestException as error:
            last_error = str(error)

        if attempt < config.MAX_ATTEMPTS:
            log.warning("  attempt %d failed (%s), retrying in %.0fs",
                        attempt, last_error, wait)
            time.sleep(wait)
            wait = wait * 2

    raise DataSourceError("gave up after %d attempts: %s"
                          % (config.MAX_ATTEMPTS, last_error))


def to_unix_seconds(date_text):
    """'2020-01-01' -> seconds since 1970 at midnight UTC."""
    moment = datetime.strptime(date_text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(moment.timestamp())


class YahooClient:
    """Daily prices from Yahoo Finance."""

    def __init__(self):
        self.request_count = 0

    def fetch(self, symbol, fields, start_date, end_date):
        # Yahoo's end time is exclusive, so ask for midnight *after* end_date,
        # otherwise the last day (e.g. 31 Dec 2025) would be missing.
        end_exclusive = (datetime.strptime(end_date, "%Y-%m-%d")
                         + timedelta(days=1)).strftime("%Y-%m-%d")
        params = {
            "period1": to_unix_seconds(start_date),
            "period2": to_unix_seconds(end_exclusive),
            "interval": "1d",
            "events": "div,split",
        }
        self.request_count += 1
        response = get_with_retry(YAHOO_URL.format(symbol=symbol), params, YAHOO_HEADERS)

        try:
            result = response.json()["chart"]["result"][0]
            timestamps = result["timestamp"]
            quote = result["indicators"]["quote"][0]
        except (KeyError, IndexError, TypeError, ValueError):
            raise DataSourceError("unexpected Yahoo response for %s" % symbol)

        # Yahoo gives a Unix timestamp for each session's open.
        # Convert it to the trading date in New York.
        dates = (pd.to_datetime(timestamps, unit="s", utc=True)
                 .tz_convert("America/New_York")
                 .strftime("%Y-%m-%d"))

        columns = {
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        }
        adjclose_block = result["indicators"].get("adjclose")
        if adjclose_block:
            columns["adjclose"] = adjclose_block[0].get("adjclose")

        pieces = []
        for field in fields:
            values = columns.get(field)
            if values is None:
                raise DataSourceError("Yahoo response for %s has no '%s'" % (symbol, field))
            pieces.append(pd.DataFrame({"date": list(dates), "field": field,
                                        "value": values}))

        frame = pd.concat(pieces, ignore_index=True)
        return check_frame(frame, symbol, start_date, end_date)


class FredClient:
    """Daily economic series from FRED, via the keyless CSV download."""

    def __init__(self):
        self.request_count = 0

    def fetch(self, symbol, fields, start_date, end_date):
        params = {"id": symbol, "cosd": start_date, "coed": end_date}
        self.request_count += 1
        response = get_with_retry(FRED_URL, params, FRED_HEADERS)

        # FRED marks missing days with "." (older files) or leaves them blank.
        table = pd.read_csv(io.StringIO(response.text), na_values=["."])
        if table.shape[1] != 2:
            raise DataSourceError("unexpected FRED CSV layout for %s" % symbol)

        table.columns = ["date", "value"]
        table["field"] = fields[0]          # FRED series have a single value
        table["value"] = pd.to_numeric(table["value"], errors="coerce")
        frame = table[["date", "field", "value"]]
        return check_frame(frame, symbol, start_date, end_date)


def check_frame(frame, symbol, start_date, end_date):
    """
    Basic sanity checks on what came back from an API.

    An empty answer is treated as a failure, not as success: some APIs
    return "200 OK" with no data when something is wrong.
    Deeper checks (outliers, gaps, duplicates) are part of validation (T4).
    """
    if frame.empty:
        raise DataSourceError("no rows returned for %s" % symbol)

    frame = frame[(frame["date"] >= start_date) & (frame["date"] <= end_date)]
    if frame.empty:
        raise DataSourceError("no rows for %s inside %s..%s"
                              % (symbol, start_date, end_date))
    return frame.reset_index(drop=True)
