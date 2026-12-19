"""
Backtest: turn Buy / Hold / Sell actions into positions and daily returns (T6).

Timing (T5 decision D1): the decision on day t is made after the close of t,
filled at the open of t+1 and held until the open of t+2. The return of that
holding period is fwd_return_t = ln(open[t+2] / open[t+1]), stored in
feature_daily. The label is built from the same return, so the backtest and
the label describe exactly the same trade.

Two ways to read the actions (T6 decision D1):

  target position (main)   Buy = +1 (long), Hold = 0 (flat, in cash), Sell = -1 (short)
                           This is the action the label rewards: the label is
                           the best action under the utility
                           position * return - LABEL_K * sigma * |position|.
  long-only (second)       Buy = go long, Sell = go to cash, Hold = keep the
                           position from the day before. Plain trading English;
                           same predictions, no shorting.

Rules (T6 decision D3):
  - cost: COST_BPS basis points (1 bp = 0.01%) per unit of position change,
    so flat -> long costs 2 bp and long -> short costs 4 bp
  - cash earns 0%, no leverage, no dividends (^GSPC is a price index)
  - each test year starts flat, because each fold has its own model
"""

import numpy as np

import config

SELL, HOLD, BUY = 0, 1, 2


def positions_target(actions):
    """Main reading: position = action - 1, i.e. Sell -1, Hold 0, Buy +1."""
    return np.asarray(actions, dtype="float64") - 1.0


def positions_long_only(actions):
    """
    Second reading: Buy -> 1, Sell -> 0, Hold -> keep yesterday's position.
    Starts flat, so a Hold on the first day means flat.
    """
    positions = np.zeros(len(actions), dtype="float64")
    current = 0.0
    for i, action in enumerate(actions):
        if action == BUY:
            current = 1.0
        elif action == SELL:
            current = 0.0
        # HOLD: keep current
        positions[i] = current
    return positions


POSITION_RULES = {
    "target": positions_target,
    "long_only": positions_long_only,
}


def run_backtest(positions, fwd_returns, cost_bps):
    """
    Daily strategy returns after costs.

        R_t = exp(fwd_return_t) - 1                   simple return of the index
        g_t = position_t * R_t - cost * |position_t - position_t-1|
        position before the first day = 0 (start flat)

    Returns (daily_returns, equity) where equity_t = product of (1 + g) up to t.
    """
    positions = np.asarray(positions, dtype="float64")
    simple_returns = np.expm1(np.asarray(fwd_returns, dtype="float64"))
    previous = np.concatenate([[0.0], positions[:-1]])
    cost = cost_bps / 10000.0
    daily = positions * simple_returns - cost * np.abs(positions - previous)
    equity = np.cumprod(1.0 + daily)
    return daily, equity


def sharpe_ratio(daily_returns):
    """Annualised Sharpe ratio, risk-free rate taken as 0: mean / std * sqrt(252)."""
    spread = np.std(daily_returns)
    if spread == 0:
        return 0.0
    return float(np.mean(daily_returns) / spread * np.sqrt(config.TRADING_DAYS_PER_YEAR))


def max_drawdown(equity):
    """Largest fall from a running peak, as a negative fraction (e.g. -0.25)."""
    curve = np.concatenate([[1.0], equity])     # the year starts at 1.0
    peaks = np.maximum.accumulate(curve)
    return float(np.min(curve / peaks - 1.0))


def summarise_backtest(positions, daily_returns, equity):
    """The trading metrics of T6 section 4.1, as a dictionary."""
    positions = np.asarray(positions, dtype="float64")
    previous = np.concatenate([[0.0], positions[:-1]])
    in_market = positions != 0
    if in_market.any():
        hit_rate = float(np.mean(daily_returns[in_market] > 0))
    else:
        hit_rate = 0.0
    days = len(daily_returns)
    total_return = float(equity[-1] - 1.0)
    return {
        "total_return": total_return,
        "annual_return": float((1.0 + total_return) ** (config.TRADING_DAYS_PER_YEAR / days) - 1.0),
        "sharpe": sharpe_ratio(daily_returns),
        "max_drawdown": max_drawdown(equity),
        "turnover": float(np.sum(np.abs(positions - previous))),
        "time_in_market": float(np.mean(in_market)),
        "hit_rate": hit_rate,
    }
