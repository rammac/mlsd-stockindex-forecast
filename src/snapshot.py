"""
Frozen copy of the raw data, committed to the repository.

Why: Yahoo's endpoint is unofficial and can rate-limit or change without
notice. If it fails on the day the code is marked, the pipeline would
stop. The snapshot is a *fallback*: the real API path always runs first,
and the snapshot is only used for a series whose download failed.

Each file has a SHA-256 checksum in checksums.json, so we can prove the
fallback data is exactly the data used in the report and has not been
edited by hand.
"""

import hashlib
import json
import logging
import os

import pandas as pd

import config

log = logging.getLogger(__name__)


def snapshot_path(series_id):
    return os.path.join(config.SNAPSHOT_DIR, series_id + ".csv")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def write_snapshot(database):
    """Export every series from the database to CSV and record checksums."""
    os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
    checksums = {}

    for series in config.SERIES:
        series_id = series["series_id"]
        frame = database.load_raw_long(series_id)
        path = snapshot_path(series_id)
        frame.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
        checksums[series_id] = file_sha256(path)
        log.info("  snapshot %-6s %6d rows  sha256=%s...",
                 series_id, len(frame), checksums[series_id][:12])

    with open(config.CHECKSUM_FILE, "w") as handle:
        json.dump(checksums, handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_snapshot(series_id, start_date, end_date):
    """
    Load one series from the snapshot, after checking its checksum.
    Returns a DataFrame with columns date, field, value.
    """
    path = snapshot_path(series_id)
    if not os.path.exists(path) or not os.path.exists(config.CHECKSUM_FILE):
        raise FileNotFoundError("no snapshot for %s" % series_id)

    with open(config.CHECKSUM_FILE) as handle:
        expected = json.load(handle).get(series_id)
    actual = file_sha256(path)
    if expected != actual:
        raise ValueError("snapshot checksum mismatch for %s" % series_id)

    frame = pd.read_csv(path, dtype={"date": str, "field": str})
    keep = (frame["date"] >= start_date) & (frame["date"] <= end_date)
    return frame[keep].reset_index(drop=True)
