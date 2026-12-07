"""
Join ("marry") the separate sources onto one daily table.

Rules, chosen so that no future information can leak into a row:

  * The S&P 500 (^GSPC) trading days are the master calendar. A row exists
    only for days the market was open.
  * VIX: we take the value for the same day, or the most recent earlier
    value. The VIX close is known at the market close, when our decision
    is made.
  * 10-year yield: the Fed publishes day t's yield on the next business
    day, so on day t we may only use a value from *before* t
    (strictly earlier date).
  * Bond-market holidays (e.g. Columbus Day) differ from stock-market
    holidays, so some days have no fresh value. We carry the last value
    forward, but never from more than MAX_STALE_DAYS calendar days ago,
    and we record how old the value is so validation can see it.

Raw data in the database is never modified; this view is rebuilt from it.
"""

import logging

import pandas as pd

import config

log = logging.getLogger(__name__)

MAX_STALE_DAYS = config.MAX_STALE_DAYS   # covers a long weekend plus one holiday


def attach(calendar, other, column_map, same_day_allowed):
    """
    For every date in `calendar`, find the latest row of `other` dated on or
    before it (or strictly before it when same_day_allowed is False).
    Adds the selected columns plus an <name>_age_days column.
    """
    # Left side: our calendar, with the date as an ordinary column.
    left = calendar.copy()
    left["date"] = left.index
    left = left.reset_index(drop=True)

    # Right side: only the columns we want, renamed, without empty days.
    right = other[list(column_map.keys())].rename(columns=column_map)
    right = right.dropna(how="all")
    right["date"] = right.index
    right["source_date"] = right.index      # remember where each value came from
    right = right.reset_index(drop=True)

    merged = pd.merge_asof(
        left,
        right,
        on="date",
        direction="backward",
        allow_exact_matches=same_day_allowed,
        tolerance=pd.Timedelta(days=MAX_STALE_DAYS),
    )
    prefix = list(column_map.values())[0]
    merged[prefix + "_age_days"] = (merged["date"] - merged["source_date"]).dt.days
    return merged.drop(columns=["source_date"]).set_index("date")


def build_daily_aligned(database, start_date, end_date):
    gspc = database.load_series("GSPC", start_date, end_date)
    spy = database.load_series("SPY", start_date, end_date)
    vix = database.load_series("VIX", start_date, end_date)
    dgs10 = database.load_series("DGS10", start_date, end_date)

    # Master calendar: every day the S&P 500 traded.
    table = gspc.rename(columns=lambda name: "gspc_" + name)
    table = table[["gspc_open", "gspc_high", "gspc_low", "gspc_close", "gspc_volume"]]
    table.index.name = None

    # SPY trades on exactly the same days, so a plain join is enough.
    table = table.join(spy.rename(columns={"adjclose": "spy_adjclose",
                                           "volume": "spy_volume"}))

    table = attach(table, vix, {"close": "vix_close"}, same_day_allowed=True)
    table = attach(table, dgs10, {"yield": "dgs10_yield"}, same_day_allowed=False)

    table = table.reset_index()
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")

    log.info("Aligned table: %d trading days, %s..%s",
             len(table), table["date"].iloc[0], table["date"].iloc[-1])
    log.info("  VIX missing on %d days, 10Y missing on %d days (stale > %d days)",
             table["vix_close"].isna().sum(), table["dgs10_yield"].isna().sum(),
             MAX_STALE_DAYS)
    return table
