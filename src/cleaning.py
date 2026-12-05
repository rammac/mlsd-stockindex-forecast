"""
Build the clean daily table (T4) from the aligned table.

The clean table holds only what the model is allowed to use, with no
empty cells. Every change from the aligned table follows a fixed rule
and comes from a validation issue, so the full list of changes can be read
back from the data_issue table:

  1. Rows flagged "dropped" by validation are removed
     (in practice: 2020-01-02, which has no earlier 10Y yield).
  2. ^GSPC volume is left out. It is a noisy aggregate and is zero on
     2023-05-24; SPY volume is the liquidity input instead.
  3. Nothing else. No clipping, no smoothing, no filling across long gaps.
     Anything that has to learn a number from the data (scaling, clipping
     limits) happens later, inside each training fold (T5), so no
     information from the test period can leak into training.

The raw table is never modified. Values stay float64 here; the cast to
float32 happens only when model inputs are built (T5).
"""

import logging

log = logging.getLogger(__name__)

CLEAN_COLUMNS = [
    "date",
    "gspc_open",
    "gspc_high",
    "gspc_low",
    "gspc_close",
    "spy_adjclose",
    "spy_volume",
    "vix_close",
    "dgs10_yield",
    "dgs10_age_days",
]


def build_quality_flags(dates, issues):
    """
    For each date, join the names of the checks that flagged it but kept it
    (e.g. "V9_zero_volume"). Empty text means nothing was flagged.
    """
    flags_by_date = {}
    for issue in issues:
        if issue.action == "dropped":
            continue
        flags_by_date.setdefault(issue.date, [])
        if issue.check_name not in flags_by_date[issue.date]:
            flags_by_date[issue.date].append(issue.check_name)

    flags = []
    for date in dates:
        flags.append(";".join(sorted(flags_by_date.get(date, []))))
    return flags


def build_clean_daily(aligned, issues):
    """
    Return the clean daily table.

    aligned : DataFrame from build_daily_aligned
    issues  : list of DataIssue from validation
    """
    dropped_dates = set()
    for issue in issues:
        if issue.action == "dropped":
            dropped_dates.add(issue.date)

    keep = ~aligned["date"].isin(dropped_dates)
    clean = aligned.loc[keep].copy()
    clean = clean.rename(columns={"dgs10_yield_age_days": "dgs10_age_days"})
    clean = clean[CLEAN_COLUMNS]
    clean["dgs10_age_days"] = clean["dgs10_age_days"].astype("int64")
    clean["quality_flags"] = build_quality_flags(clean["date"], issues)
    clean = clean.reset_index(drop=True)

    log.info("Clean table: %d of %d days kept (dropped: %s)",
             len(clean), len(aligned), ", ".join(sorted(dropped_dates)) or "none")
    return clean
