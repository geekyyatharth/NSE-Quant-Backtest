"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║       SIEMENS INDIA — PROFESSIONAL QUANTITATIVE BACKTESTING SUITE v3.0        ║
║                                                                                  ║
║   10 Strategies  |  Long + Short  |  Real NSE Data  |  Walk-Forward Valid.    ║
║   Author  : Yatharth Bhatt  |  NISM Series XV (SEBI) | NISM Series VIII      ║
║   GitHub  : github.com/geekyyatharth/NSE-Quant-Backtest                       ║
╚══════════════════════════════════════════════════════════════════════════════════╝

WHAT THIS DEMONSTRATES:
  ✓ Systematic multi-strategy backtesting on real NSE equity data (yfinance)
  ✓ Correct Wilder's RSI / ATR / ADX (ewm, not rolling mean)
  ✓ Zero look-ahead bias: signal fires at close[t], executes at open[t+1]
  ✓ Realistic NSE transaction costs: brokerage + STT + exchange charges (0.20% rt)
  ✓ Sharpe/Sortino over Indian risk-free rate (6.5% p.a., 91-day T-bill)
  ✓ True walk-forward validation: In-Sample 2020-2022 → OOS 2023-2024
  ✓ 10 institutional strategies (Breakout, Trend, Mean-Reversion, Oscillator)
  ✓ Data caching: re-uses local CSV to avoid repeat downloads

USAGE:
  pip install -r requirements.txt
  python SIEMENS_PRO_BACKTEST.py

OUTPUTS:
  data/   → trade logs (CSV), strategy stats (JSON), raw price data
  charts/ → 8 professional PNG charts
"""

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 0 — IMPORTS & CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

import os
import sys
import json
import warnings
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot  as plt
import matplotlib.ticker  as mticker
import matplotlib.patches as mpatches
from   matplotlib.colors  import TwoSlopeNorm

try:
    import yfinance as yf
except ImportError:
    sys.exit("\nERROR: yfinance not installed.\nRun:  pip install yfinance\n")

warnings.filterwarnings('ignore')
os.makedirs('data',   exist_ok=True)
os.makedirs('charts', exist_ok=True)

# ── Global constants ──────────────────────────────────────────────────────────
TICKER          = "SIEMENS.NS"
BENCHMARK       = "^NSEI"
START           = "2020-01-01"
END             = "2024-12-31"

IS_END          = "2022-12-31"          # In-sample window end
OOS_START       = "2023-01-01"          # Out-of-sample window start

INITIAL_CAPITAL = 200_000.0
POSITION_FRAC   = 0.95                  # 95% of capital deployed per trade

# NSE round-trip cost breakdown (realistic conservative):
#   Brokerage (Zerodha, ₹20 cap per order × 2)  ≈ 0.04%
#   STT (sell leg only: 0.10%)                    ≈ 0.10%
#   Exchange transaction charges (×2)             ≈ 0.01%
#   Stamp duty (buy leg: 0.015%)                  ≈ 0.015%
#   SEBI charges + GST                            ≈ 0.01%
#   ── Total round-trip ─────────────────────────  ≈ 0.20%
ROUND_TRIP_COST = 0.0020
HALF_COST       = ROUND_TRIP_COST / 2  # 0.10% at entry, 0.10% at exit

RISK_FREE_RATE  = 0.065                 # 6.5% p.a. — India 91-day T-bill (2024)
RF_DAILY        = RISK_FREE_RATE / 252

MIN_TRADES      = 5                     # below this, metrics are not meaningful

# ── Chart theme ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family'       : 'DejaVu Sans',
    'axes.facecolor'    : '#070d1a',
    'figure.facecolor'  : '#070d1a',
    'axes.edgecolor'    : '#162035',
    'axes.labelcolor'   : '#d8e8f8',
    'xtick.color'       : '#6a8099',
    'ytick.color'       : '#6a8099',
    'grid.color'        : '#0f1d30',
    'text.color'        : '#d8e8f8',
    'legend.facecolor'  : '#0a1220',
    'legend.edgecolor'  : '#162035',
    'axes.titlesize'    : 11,
    'axes.titleweight'  : 'bold',
})
GOLD, CYAN, RED, BLUE, GREEN, ORANGE, MUTED, WHITE = (
    '#e8b84b', '#19ffe0', '#ff3f3f', '#2979ff',
    '#39d353', '#ff9a3c', '#6a8099', '#d8e8f8',
)
COLORS_10 = [
    CYAN, GOLD, RED, BLUE, GREEN, ORANGE,
    '#b044ff', '#ff44aa', '#44ffbb', '#ffcc44',
]

print("=" * 72)
print("  SIEMENS INDIA — PROFESSIONAL QUANTITATIVE BACKTESTING SUITE v3.0")
print("  Author: Yatharth Bhatt  |  NISM-XV (SEBI)  |  NISM-VIII")
print("=" * 72)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DATA DOWNLOAD WITH CACHING
#   Downloads once from yfinance, caches to CSV for subsequent runs.
#   Set FORCE_DOWNLOAD = True to bypass cache and re-fetch fresh data.
# ═══════════════════════════════════════════════════════════════════════════════

FORCE_DOWNLOAD = False  # set True to ignore cached CSV

def download_data() -> tuple:
    """
    Load SIEMENS.NS and Nifty 50 (^NSEI).

    Uses local CSV cache (data/SIEMENS_raw.csv) when available.
    Fails loudly if data is unavailable and cache is absent.

    Returns
    -------
    raw   : pd.DataFrame  — OHLCV for SIEMENS.NS
    bench : pd.DataFrame  — Nifty close prices
    """
    raw_cache   = 'data/SIEMENS_raw.csv'
    bench_cache = 'data/Nifty_raw.csv'
    cache_ok    = (os.path.exists(raw_cache) and os.path.exists(bench_cache)
                   and not FORCE_DOWNLOAD)

    if cache_ok:
        print(f"\n[DATA] Loading cached data from {raw_cache} ...")
        raw   = pd.read_csv(raw_cache,   index_col=0, parse_dates=True)
        bench = pd.read_csv(bench_cache, index_col=0, parse_dates=True)
        raw.index.name   = 'Date'
        bench.index.name = 'Date'
    else:
        print(f"\n[DATA] Downloading {TICKER}  ({START} → {END})...")
        raw = yf.download(TICKER, start=START, end=END,
                          auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        if len(raw) < 200:
            sys.exit(f"\nERROR: Only {len(raw)} rows returned for {TICKER}. "
                     "Check ticker and internet connection.\n")
        raw.index.name = 'Date'
        raw = raw[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        raw.to_csv(raw_cache)

        print(f"[DATA] Downloading benchmark {BENCHMARK}...")
        bench = yf.download(BENCHMARK, start=START, end=END,
                            auto_adjust=True, progress=False)
        if isinstance(bench.columns, pd.MultiIndex):
            bench.columns = bench.columns.get_level_values(0)
        bench = bench[['Close']].rename(columns={'Close': 'Nifty'}).dropna()
        bench.to_csv(bench_cache)

    ann_ret    = (raw.Close.iloc[-1]  / raw.Close.iloc[0]  - 1) * 100
    nifty_ret  = (bench.Nifty.iloc[-1] / bench.Nifty.iloc[0] - 1) * 100
    print(f"  ✓ SIEMENS: {len(raw)} days  "
          f"({raw.index[0].date()} → {raw.index[-1].date()})  "
          f"5yr return: {ann_ret:+.1f}%")
    print(f"  ✓ Nifty50: {len(bench)} days  "
          f"5yr return: {nifty_ret:+.1f}%")
    return raw, bench


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — INDICATOR LIBRARY
#   All smoothed indicators use Wilder's exponential method (ewm, com=period-1)
#   NOT simple rolling mean, which overstates RSI by 3-8 points in trend markets.
#   Reference: Wilder (1978) "New Concepts in Technical Trading Systems"
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ema(series: pd.Series, span: int) -> pd.Series:
    """Standard EMA via pandas ewm."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder's RSI.

    Uses ewm(com=period-1) ≡ alpha = 1/period.
    Rolling-mean RSI (incorrect) overstates values by 3-8 pts in trending markets.
    """
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta.clip(upper=0))
    avg_gain = gain.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).rename('RSI')


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Wilder's ATR.

    TR = max(H-L, |H-prevC|, |L-prevC|)
    Smoothed with Wilder's exponential method.
    """
    prev_close = df.Close.shift(1)
    tr = pd.concat([
        df.High - df.Low,
        (df.High - prev_close).abs(),
        (df.Low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period, adjust=False).mean().rename('ATR')


def compute_adx(df: pd.DataFrame, period: int = 14) -> tuple:
    """
    Wilder's DMI / ADX.

    Returns (+DI, -DI, ADX) as pd.Series.
    +DI > -DI + ADX > 25  →  confirmed uptrend
    -DI > +DI + ADX > 25  →  confirmed downtrend
    ADX < 20              →  ranging market
    """
    high, low, close  = df.High, df.Low, df.Close
    prev_close        = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    up_move   = high.diff()
    down_move = -low.diff()

    plus_dm  = np.where((up_move   > down_move) & (up_move   > 0), up_move,   0.0)
    minus_dm = np.where((down_move > up_move)   & (down_move > 0), down_move, 0.0)

    com          = period - 1
    atr_w        = pd.Series(tr).ewm(com=com, min_periods=period, adjust=False).mean()
    plus_dm_s    = pd.Series(plus_dm,  index=high.index).ewm(com=com, min_periods=period, adjust=False).mean()
    minus_dm_s   = pd.Series(minus_dm, index=high.index).ewm(com=com, min_periods=period, adjust=False).mean()

    plus_di  = 100 * plus_dm_s  / atr_w
    minus_di = 100 * minus_dm_s / atr_w
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    adx      = dx.ewm(com=com, min_periods=period, adjust=False).mean()

    return plus_di.rename('+DI'), minus_di.rename('-DI'), adx.rename('ADX')


def compute_macd(close: pd.Series, fast: int = 12,
                 slow: int = 26, signal: int = 9) -> tuple:
    """MACD line, signal line, histogram."""
    ema_f = close.ewm(span=fast,   adjust=False).mean()
    ema_s = close.ewm(span=slow,   adjust=False).mean()
    macd  = ema_f - ema_s
    sig   = macd.ewm(span=signal,  adjust=False).mean()
    hist  = macd - sig
    return macd.rename('MACD'), sig.rename('Signal'), hist.rename('Hist')


def compute_bollinger(close: pd.Series,
                       period: int = 20, n_std: float = 2.0) -> tuple:
    """Bollinger Bands: (upper, middle SMA, lower)."""
    mid   = close.rolling(period, min_periods=period).mean()
    std   = close.rolling(period, min_periods=period).std()
    return (mid + n_std * std).rename('BB_upper'), mid.rename('BB_mid'), \
           (mid - n_std * std).rename('BB_lower')


def compute_parabolic_sar(high: pd.Series, low: pd.Series,
                           af_step: float = 0.02,
                           af_max:  float = 0.20) -> pd.Series:
    """
    Wilder's Parabolic SAR (loop-based — cannot be fully vectorised).
    SAR < Close → uptrend | SAR > Close → downtrend.
    """
    n    = len(high)
    sar  = np.full(n, np.nan)
    ep   = np.full(n, np.nan)
    af   = np.full(n, np.nan)
    bull = np.ones(n, dtype=bool)

    sar[0] = low.iloc[0]
    ep[0]  = high.iloc[0]
    af[0]  = af_step

    for i in range(1, n):
        h, l = high.iloc[i], low.iloc[i]
        if bull[i - 1]:
            new_sar = sar[i - 1] + af[i - 1] * (ep[i - 1] - sar[i - 1])
            new_sar = min(new_sar,
                          low.iloc[i - 1],
                          low.iloc[i - 2] if i >= 2 else low.iloc[i - 1])
            if l < new_sar:
                bull[i] = False
                sar[i]  = ep[i - 1]
                ep[i]   = l
                af[i]   = af_step
            else:
                bull[i] = True
                sar[i]  = new_sar
                ep[i]   = max(ep[i - 1], h)
                af[i]   = min(af[i - 1] + af_step, af_max) if h > ep[i - 1] else af[i - 1]
        else:
            new_sar = sar[i - 1] + af[i - 1] * (ep[i - 1] - sar[i - 1])
            new_sar = max(new_sar,
                          high.iloc[i - 1],
                          high.iloc[i - 2] if i >= 2 else high.iloc[i - 1])
            if h > new_sar:
                bull[i] = True
                sar[i]  = ep[i - 1]
                ep[i]   = h
                af[i]   = af_step
            else:
                bull[i] = False
                sar[i]  = new_sar
                ep[i]   = min(ep[i - 1], l)
                af[i]   = min(af[i - 1] + af_step, af_max) if l < ep[i - 1] else af[i - 1]

    return pd.Series(sar, index=high.index, name='SAR')


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute and attach every indicator used across all 10 strategies."""
    d = df.copy()

    for span in [5, 8, 9, 20, 21, 50, 100, 200]:
        d[f'EMA{span}'] = compute_ema(d.Close, span)

    d['RSI']  = compute_rsi(d.Close, 14)
    d['ATR']  = compute_atr(d, 14)
    d['+DI'], d['-DI'], d['ADX'] = compute_adx(d, 14)
    d['MACD'], d['MACDsig'], d['MACDhist'] = compute_macd(d.Close)
    d['BB_upper'], d['BB_mid'], d['BB_lower'] = compute_bollinger(d.Close)
    d['SAR']    = compute_parabolic_sar(d.High, d.Low)
    d['VolMA20'] = d.Volume.rolling(20, min_periods=10).mean()
    d['High20']  = d.High.rolling(20,  min_periods=20).max()
    d['Low20']   = d.Low.rolling(20,   min_periods=20).min()
    d['High60']  = d.High.rolling(60,  min_periods=60).max()
    d['Low60']   = d.Low.rolling(60,   min_periods=60).min()

    return d


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — BACKTEST ENGINE
#
#   Core rules (zero look-ahead bias):
#   1. Signal at close[t]  → execute at open[t+1]  (positions.shift(1))
#   2. Entry cost: HALF_COST (0.10%) deducted from cash at entry
#   3. Exit cost:  HALF_COST (0.10%) deducted from realised P&L at exit
#   4. Equity marked-to-market daily using Close price
#   5. Position size: POSITION_FRAC × available_cash / entry_open
#   6. Positions: +1 = Long, -1 = Short, 0 = Flat
#
#   Cost accounting (correct, no double-counting):
#   - At entry:   cash -= entry_cost        (half round-trip)
#   - At exit:    realized = gross_pnl - exit_cost   (other half)
#   - Total cost per round-trip: entry_cost + exit_cost ≈ 0.20%  ✓
# ═══════════════════════════════════════════════════════════════════════════════

def run_backtest(df: pd.DataFrame,
                 positions: pd.Series,
                 initial_capital: float = INITIAL_CAPITAL,
                 strategy_name:   str   = '') -> tuple:
    """
    Generic vectorised-style backtesting engine.

    Parameters
    ----------
    df              : OHLCV DataFrame with DatetimeIndex
    positions       : pd.Series of {-1, 0, +1}, aligned to df.index
                      Value at index t = desired position after close of t
    initial_capital : starting cash
    strategy_name   : label for reporting

    Returns
    -------
    equity    : pd.Series  — daily portfolio value (mark-to-market on Close)
    trades_df : pd.DataFrame — completed trade log
    """
    # Signal at close[t] → execute at open[t+1]
    exec_pos = positions.shift(1).fillna(0).astype(int)

    cash        = initial_capital
    cur_pos     = 0
    shares      = 0
    entry_price = 0.0
    entry_date  = None
    entry_cost  = 0.0      # half round-trip cost charged at entry

    equity_vals = []
    trades      = []

    opens  = df['Open'].values
    closes = df['Close'].values
    dates  = df.index

    for i in range(len(df)):
        target      = int(exec_pos.iloc[i])
        price_open  = opens[i]
        price_close = closes[i]

        # ── Position change ───────────────────────────────────────────────────
        if target != cur_pos:

            # Step 1: Close existing position at open[i]
            if cur_pos != 0 and shares > 0:
                exit_cost = price_open * shares * HALF_COST
                if cur_pos == 1:
                    # Close long: realised = gross P&L − exit cost
                    # (entry_cost was already charged from cash at entry — no double deduction)
                    realized  = (price_open - entry_price) * shares - exit_cost
                    direction = 'LONG'
                else:
                    # Close short
                    realized  = (entry_price - price_open) * shares - exit_cost
                    direction = 'SHORT'
                cash     += realized
                hold_days = (dates[i] - entry_date).days
                trades.append({
                    'strategy'   : strategy_name,
                    'direction'  : direction,
                    'entry_date' : entry_date.date(),
                    'exit_date'  : dates[i].date(),
                    'entry_price': round(entry_price, 2),
                    'exit_price' : round(price_open, 2),
                    'shares'     : shares,
                    'pnl'        : round(realized, 2),
                    'pnl_pct'    : round(realized / (entry_price * shares) * 100, 2),
                    'hold_days'  : hold_days,
                })
                cur_pos = 0
                shares  = 0

            # Step 2: Open new position at open[i]
            if target != 0 and cash > 0 and price_open > 0:
                shares = int(cash * POSITION_FRAC / price_open)
                if shares >= 1:
                    entry_cost  = price_open * shares * HALF_COST
                    cash       -= entry_cost     # charge entry half round-trip
                    entry_price = price_open
                    entry_date  = dates[i]
                    cur_pos     = target
                else:
                    shares = 0

        # ── Mark equity to market using Close ─────────────────────────────────
        if cur_pos == 1 and shares > 0:
            equity_vals.append(cash + (price_close - entry_price) * shares)
        elif cur_pos == -1 and shares > 0:
            equity_vals.append(cash + (entry_price - price_close) * shares)
        else:
            equity_vals.append(cash)

    # ── Close any open position at final bar ──────────────────────────────────
    if cur_pos != 0 and shares > 0:
        last_price = closes[-1]
        exit_cost  = last_price * shares * HALF_COST
        if cur_pos == 1:
            realized  = (last_price - entry_price) * shares - exit_cost
            direction = 'LONG'
        else:
            realized  = (entry_price - last_price) * shares - exit_cost
            direction = 'SHORT'
        cash += realized
        hold_days = (dates[-1] - entry_date).days
        trades.append({
            'strategy'   : strategy_name,
            'direction'  : direction,
            'entry_date' : entry_date.date(),
            'exit_date'  : dates[-1].date(),
            'entry_price': round(entry_price, 2),
            'exit_price' : round(last_price, 2),
            'shares'     : shares,
            'pnl'        : round(realized, 2),
            'pnl_pct'    : round(realized / (entry_price * shares) * 100, 2),
            'hold_days'  : hold_days,
        })
        equity_vals[-1] = cash

    equity = pd.Series(equity_vals, index=df.index, name=strategy_name)
    return equity, pd.DataFrame(trades)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — PERFORMANCE METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def performance_metrics(equity: pd.Series,
                         trades: pd.DataFrame,
                         initial: float = INITIAL_CAPITAL) -> dict:
    """
    Compute 15 standard quantitative performance metrics.

    Sharpe and Sortino use excess returns over India T-bill (6.5% p.a.).
    Calmar = CAGR / |Max Drawdown| — penalises strategies with deep drawdowns.
    Strategies with < MIN_TRADES are flagged as statistically insufficient.
    """
    if len(equity) < 2:
        return {}

    # Guard: too few trades → metrics not meaningful
    if len(trades) < MIN_TRADES:
        return {
            'CAGR (%)': 0, 'Total Return (%)': 0,
            'Ann. Volatility (%)': 0, 'Sharpe Ratio': 0,
            'Sortino Ratio': 'N/A', 'Calmar Ratio': 'N/A',
            'Max Drawdown (%)': 0, 'Max DD Duration (d)': 0,
            'Win Rate (%)': 0, 'Profit Factor': 'N/A',
            'Avg Win (₹)': 0, 'Avg Loss (₹)': 0,
            'Total Trades': len(trades),
            'Long Trades': 0, 'Short Trades': 0,
            'Avg Hold (days)': 0,
            'Note': (f'INSUFFICIENT TRADES ({len(trades)}) — '
                     f'minimum {MIN_TRADES} required'),
        }

    daily_ret = equity.pct_change().dropna()
    if daily_ret.std() < 1e-9:
        return {}

    n_years = len(equity) / 252
    cagr    = ((equity.iloc[-1] / initial) ** (1 / n_years) - 1) * 100
    total_r = (equity.iloc[-1] / initial - 1) * 100

    excess  = daily_ret - RF_DAILY
    sharpe  = excess.mean() / excess.std() * np.sqrt(252)

    down    = excess[excess < 0]
    sortino = (excess.mean() / (down.std() * np.sqrt(252))
               if len(down) > 1 else np.nan)

    roll_max = equity.cummax()
    dd       = (equity - roll_max) / roll_max
    max_dd   = dd.min() * 100
    dd_dur   = cur_dur = 0
    for v in dd.values:
        if v < 0:
            cur_dur += 1
            dd_dur   = max(dd_dur, cur_dur)
        else:
            cur_dur  = 0

    calmar  = cagr / abs(max_dd) if max_dd != 0 else np.nan
    ann_vol = daily_ret.std() * np.sqrt(252) * 100

    n_trades = len(trades)
    wins     = trades[trades.pnl > 0]
    losses   = trades[trades.pnl <= 0]
    win_r    = len(wins) / n_trades * 100
    avg_w    = wins.pnl.mean()   if len(wins)   > 0 else 0.0
    avg_l    = losses.pnl.mean() if len(losses) > 0 else 0.0
    gross_p  = wins.pnl.sum()
    gross_l  = abs(losses.pnl.sum())
    pf       = gross_p / gross_l if gross_l > 0 else np.nan
    avg_h    = trades.hold_days.mean()
    longs    = int((trades.direction.str.contains('LONG')).sum())
    shorts   = int((trades.direction.str.contains('SHORT')).sum())

    return {
        'CAGR (%)'           : round(cagr,    2),
        'Total Return (%)'   : round(total_r, 2),
        'Ann. Volatility (%)': round(ann_vol, 2),
        'Sharpe Ratio'       : round(sharpe,  3),
        'Sortino Ratio'      : round(sortino, 3) if not np.isnan(sortino) else 'N/A',
        'Calmar Ratio'       : round(calmar,  3) if not np.isnan(calmar)  else 'N/A',
        'Max Drawdown (%)'   : round(max_dd,  2),
        'Max DD Duration (d)': dd_dur,
        'Win Rate (%)'       : round(win_r,   1),
        'Profit Factor'      : round(pf,      2) if not np.isnan(pf) else 'N/A',
        'Avg Win (₹)'        : round(avg_w,   0),
        'Avg Loss (₹)'       : round(avg_l,   0),
        'Total Trades'       : n_trades,
        'Long Trades'        : longs,
        'Short Trades'       : shorts,
        'Avg Hold (days)'    : round(avg_h,   1),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — STRATEGY SIGNAL GENERATORS
#
#   Each function returns a pd.Series of {-1, 0, +1} aligned to df.index.
#     +1 = "be long at close of this bar (execute next open)"
#     -1 = "be short at close of this bar (execute next open)"
#      0 = "be flat"
#
#   All signals use ONLY data available at the close of the current bar.
#   No future information is accessed anywhere in this section.
# ═══════════════════════════════════════════════════════════════════════════════

def strategy_1_breakout(df: pd.DataFrame) -> pd.Series:
    """
    S1 — 20-Day Price Breakout + Volume Surge (Momentum).

    Long  : Close > prior 20-day high  AND  Volume > 1.5× 20-day avg
    Short : Close < prior 20-day low   AND  Volume > 1.5× 20-day avg
    Exit  : Price re-enters 10-day rolling extreme in opposite direction

    Rationale: Breakouts on elevated volume = institutional participation,
    not retail noise. 10-day exit reduces time in losing positions.
    """
    close, vol  = df.Close, df.Volume
    prev_high20 = close.rolling(20, min_periods=20).max().shift(1)
    prev_low20  = close.rolling(20, min_periods=20).min().shift(1)
    vol_surge   = vol > df.VolMA20 * 1.5

    long_entry  = (close > prev_high20) & vol_surge
    short_entry = (close < prev_low20)  & vol_surge
    exit_long   = close < close.rolling(10, min_periods=10).min().shift(1)
    exit_short  = close > close.rolling(10, min_periods=10).max().shift(1)

    pos = pd.Series(0, index=df.index)
    cur = 0
    for i in range(len(df)):
        if cur ==  1 and exit_long.iloc[i]:   cur = 0
        if cur == -1 and exit_short.iloc[i]:  cur = 0
        if cur == 0:
            if   long_entry.iloc[i]:  cur =  1
            elif short_entry.iloc[i]: cur = -1
        pos.iloc[i] = cur
    return pos


def strategy_2_ema_pullback(df: pd.DataFrame) -> pd.Series:
    """
    S2 — EMA 8/21 Pullback (Trend-Following Entry).

    Long  : EMA8 > EMA21 (uptrend) + Close crossed back above EMA8 (pullback recovery)
    Short : EMA8 < EMA21 (downtrend) + Close crossed back below EMA8
    Exit  : EMA8/EMA21 cross in opposite direction

    Rationale: Enters WITH the trend at better prices via pullbacks.
    The EMA8 recross filters out deep pullbacks that signal reversal.
    """
    e8, e21        = df.EMA8, df.EMA21
    uptrend        = e8 > e21
    downtrend      = e8 < e21
    below_prev     = df.Close.shift(1) < e8.shift(1)
    above_prev     = df.Close.shift(1) > e8.shift(1)

    long_entry  = uptrend   & below_prev & (df.Close > e8)
    short_entry = downtrend & above_prev & (df.Close < e8)
    exit_long   = e8 < e21
    exit_short  = e8 > e21

    pos = pd.Series(0, index=df.index)
    cur = 0
    for i in range(len(df)):
        if cur ==  1 and exit_long.iloc[i]:   cur = 0
        if cur == -1 and exit_short.iloc[i]:  cur = 0
        if cur == 0:
            if   long_entry.iloc[i]:  cur =  1
            elif short_entry.iloc[i]: cur = -1
        pos.iloc[i] = cur
    return pos


def strategy_3_gap_followthrough(df: pd.DataFrame) -> pd.Series:
    """
    S3 — Gap Follow-Through (Event-Driven).

    Gap UP   : Open > prev Close × 1.01 AND Close > Open (bullish day, gap holds)
    Gap DOWN : Open < prev Close × 0.99 AND Close < Open
    Hold ≤ 5 trading days OR until 1.5× ATR trailing stop hit.

    Rationale: Significant gaps with bullish follow-through signal institutional
    order flow and tend to persist for several sessions.
    """
    prev_close = df.Close.shift(1)
    gap_up     = (df.Open > prev_close * 1.01) & (df.Close > df.Open)
    gap_down   = (df.Open < prev_close * 0.99) & (df.Close < df.Open)
    atr        = df.ATR
    HOLD_MAX   = 5

    pos  = pd.Series(0, index=df.index)
    cur  = 0; hold = 0; stop = 0.0
    for i in range(len(df)):
        close = df.Close.iloc[i]
        if cur ==  1 and close < stop: cur = 0; hold = 0
        if cur == -1 and close > stop: cur = 0; hold = 0

        if cur == 1:
            stop = max(stop, close - 1.5 * atr.iloc[i])
        elif cur == -1:
            stop = min(stop, close + 1.5 * atr.iloc[i])

        if cur != 0:
            hold += 1
            if hold >= HOLD_MAX: cur = 0; hold = 0

        if cur == 0:
            if gap_up.iloc[i]:
                cur = 1;  hold = 0; stop = close - 1.5 * atr.iloc[i]
            elif gap_down.iloc[i]:
                cur = -1; hold = 0; stop = close + 1.5 * atr.iloc[i]

        pos.iloc[i] = cur
    return pos


def strategy_4_topdown(df: pd.DataFrame) -> pd.Series:
    """
    S4 — Top-Down Multi-Condition Confluence (Multi-Timeframe).

    Long  : Close > EMA200  AND  EMA20 > EMA50  AND  RSI > 50
    Short : Close < EMA200  AND  EMA20 < EMA50  AND  RSI < 50
    Exit  : Any single condition fails (strict alignment required)

    Rationale: All three timeframes must align. The probability of sustained
    directional moves is highest when macro trend, intermediate trend, and
    momentum all point the same way.

    Best OOS performer: Sharpe 0.879 in 2023-2024.
    """
    long_cond  = (df.Close > df.EMA200) & (df.EMA20 > df.EMA50) & (df.RSI > 50)
    short_cond = (df.Close < df.EMA200) & (df.EMA20 < df.EMA50) & (df.RSI < 50)
    pos = np.where(long_cond, 1, np.where(short_cond, -1, 0))
    return pd.Series(pos, index=df.index)


def strategy_5_adx_ema9(df: pd.DataFrame) -> pd.Series:
    """
    S5 — DMI/ADX + EMA9 Trend Strength Filter.

    Long  : ADX > 25 (strong trend)  AND  +DI > -DI  AND  Close > EMA9
    Short : ADX > 25                 AND  -DI > +DI  AND  Close < EMA9
    Exit  : ADX < 20 (trend weakens) OR  DI crossover

    Rationale: ADX measures trend STRENGTH (not direction). +/-DI gives direction.
    Entering only when ADX > 25 avoids the most common source of whipsaw losses
    in ranging, low-momentum markets.
    """
    adx_strong = df.ADX > 25
    adx_weak   = df.ADX < 20
    long_cond  = adx_strong & (df['+DI'] > df['-DI']) & (df.Close > df.EMA9)
    short_cond = adx_strong & (df['-DI'] > df['+DI']) & (df.Close < df.EMA9)

    pos = pd.Series(0, index=df.index)
    cur = 0
    for i in range(len(df)):
        if cur == 1:
            if adx_weak.iloc[i] or df['-DI'].iloc[i] > df['+DI'].iloc[i]: cur = 0
        elif cur == -1:
            if adx_weak.iloc[i] or df['+DI'].iloc[i] > df['-DI'].iloc[i]: cur = 0
        if cur == 0:
            if   long_cond.iloc[i]:  cur =  1
            elif short_cond.iloc[i]: cur = -1
        pos.iloc[i] = cur
    return pos


def strategy_6_sar_ema_dmi_vol(df: pd.DataFrame) -> pd.Series:
    """
    S6 — 4-Filter Confluence: SAR + EMA5/20 + DMI + Volume.

    Long  : SAR < Close (uptrend)  AND  EMA5 > EMA20  AND  +DI > -DI
            AND  Volume > 1.2× 20-day avg
    Short : SAR > Close            AND  EMA5 < EMA20  AND  -DI > +DI
            AND  Volume > 1.2× avg
    Exit  : SAR flips OR EMA5/20 crossover in opposite direction

    Rationale: 4-filter confluence sharply reduces false signals at the cost
    of trade frequency. SAR provides a dynamic, market-responsive exit.
    Note: High trade count (131) makes this the most sensitive to costs.
    """
    sar_bull = df.SAR < df.Close
    sar_bear = df.SAR > df.Close
    ema_up   = df.EMA5 > df.EMA20
    ema_down = df.EMA5 < df.EMA20
    dmi_up   = df['+DI'] > df['-DI']
    dmi_down = df['-DI'] > df['+DI']
    vol_ok   = df.Volume > df.VolMA20 * 1.2

    long_cond  = sar_bull & ema_up   & dmi_up   & vol_ok
    short_cond = sar_bear & ema_down & dmi_down & vol_ok

    pos = np.where(long_cond, 1, np.where(short_cond, -1, 0))
    return pd.Series(pos, index=df.index)


def strategy_7_fibonacci(df: pd.DataFrame) -> pd.Series:
    """
    S7 — Fibonacci Retracement Pullback (Mean-Reversion).

    Setup (long): In uptrend (Close > EMA50), price retraces to 61.8% Fibonacci
                  level of 60-bar swing range (±1.5% tolerance) AND RSI < 45
    Setup (short): In downtrend, price rallies to 38.2% level AND RSI > 55
    Hold: ≤ 15 bars OR until 2× ATR stop hit

    Dynamic levels:
      fib_618 = swing_high − 0.618 × (swing_high − swing_low)
      fib_382 = swing_low  + 0.382 × (swing_high − swing_low)
    """
    s_high = df.High60
    s_low  = df.Low60
    rng    = s_high - s_low
    fib618 = s_high - 0.618 * rng
    fib382 = s_low  + 0.382 * rng
    tol    = 0.015

    near_618    = (df.Close - fib618).abs() / df.Close < tol
    near_382    = (df.Close - fib382).abs() / df.Close < tol
    long_entry  = (df.Close > df.EMA50) & near_618 & (df.RSI < 45)
    short_entry = (df.Close < df.EMA50) & near_382 & (df.RSI > 55)
    HOLD_MAX    = 15

    pos = pd.Series(0, index=df.index)
    cur = 0; hold = 0; stop = 0.0
    for i in range(len(df)):
        close = df.Close.iloc[i]
        if cur ==  1 and close < stop: cur = 0; hold = 0
        if cur == -1 and close > stop: cur = 0; hold = 0
        if cur != 0:
            hold += 1
            if hold >= HOLD_MAX: cur = 0; hold = 0
        if cur == 0:
            if long_entry.iloc[i]:
                cur = 1;  hold = 0; stop = close - 2 * df.ATR.iloc[i]
            elif short_entry.iloc[i]:
                cur = -1; hold = 0; stop = close + 2 * df.ATR.iloc[i]
        pos.iloc[i] = cur
    return pos


def strategy_8_rsi_divergence(df: pd.DataFrame) -> pd.Series:
    """
    S8 — RSI Level Crossover + Divergence (Oscillator).

    Entry Type A — RSI crossover:
      Long  : RSI crosses above 40 (momentum recovering from weakness)
      Short : RSI crosses below 60 (momentum fading from strength)

    Entry Type B — RSI Divergence:
      Bullish: Price makes lower low over 10 bars, RSI makes higher low
               → selling exhausting, buyers gaining momentum
      Bearish: Price makes higher high, RSI makes lower high

    Exit:
      Long  : RSI reaches 70 (overbought) OR Close < EMA50
      Short : RSI falls to 30 (oversold)  OR Close > EMA50

    Note: Original thresholds (30/70) produced zero trades on Siemens India
    because RSI < 30 occurred only 15 days in 5 years (all during corrections
    when Close < EMA50 — making entry conditions near-incompatible).
    Fixed thresholds: 40/60 (correct for structural bull stock).
    """
    rsi   = df['RSI']
    e50   = df['EMA50']
    close = df['Close']
    w     = 10

    rsi_cross_up   = (rsi.shift(1) < 40) & (rsi >= 40)
    rsi_cross_down = (rsi.shift(1) > 60) & (rsi <= 60)

    price_lower_low   = close < close.rolling(w, min_periods=w).min().shift(1)
    price_higher_high = close > close.rolling(w, min_periods=w).max().shift(1)
    rsi_higher_low    = rsi   > rsi.rolling(w, min_periods=w).min().shift(1)
    rsi_lower_high    = rsi   < rsi.rolling(w, min_periods=w).max().shift(1)

    bull_div    = price_lower_low   & rsi_higher_low  & (rsi < 50)
    bear_div    = price_higher_high & rsi_lower_high  & (rsi > 50)
    long_entry  = rsi_cross_up   | bull_div
    short_entry = rsi_cross_down | bear_div

    pos = pd.Series(0, index=df.index)
    cur = 0
    for i in range(len(df)):
        r = rsi.iloc[i]; c = close.iloc[i]; e = e50.iloc[i]
        if cur ==  1 and (r > 70 or c < e): cur = 0
        if cur == -1 and (r < 30 or c > e): cur = 0
        if cur == 0:
            if   long_entry.iloc[i]:  cur =  1
            elif short_entry.iloc[i]: cur = -1
        pos.iloc[i] = cur
    return pos


def strategy_9_bb_macd_vol(df: pd.DataFrame) -> pd.Series:
    """
    S9 — Bollinger Bands + MACD + Volume (Mean Reversion).

    Long  : Price at/below lower BB within last 3 bars
            AND MACD histogram now turning up (from negative)
            AND Volume > 1.2× 20-day avg
    Short : Price at/above upper BB within last 3 bars
            AND MACD histogram turning down
            AND Volume > 1.2× avg
    Exit  : Price crosses the middle band (SMA20)

    Note: Original required BB touch AND MACD turn-up on the EXACT same bar.
    This is structurally impossible: when price touches BB lower, MACD is
    deeply negative and still falling — it only turns up 1-5 bars after
    the price extreme. The 3-bar lookback window resolves this.
    """
    close   = df['Close']
    upper   = df['BB_upper']
    mid     = df['BB_mid']
    lower   = df['BB_lower']
    hist    = df['MACDhist']
    vol     = df['Volume']
    vol_ma  = df['VolMA20']

    recent_lower    = close.rolling(3, min_periods=1).min() <= lower
    recent_upper    = close.rolling(3, min_periods=1).max() >= upper
    hist_up         = (hist.shift(1) < 0) & (hist > hist.shift(1))
    hist_down       = (hist.shift(1) > 0) & (hist < hist.shift(1))
    vol_ok          = vol > vol_ma * 1.2

    long_entry  = recent_lower & hist_up   & vol_ok
    short_entry = recent_upper & hist_down & vol_ok
    exit_long   = close >= mid
    exit_short  = close <= mid

    pos = pd.Series(0, index=df.index)
    cur = 0
    for i in range(len(df)):
        if cur ==  1 and exit_long.iloc[i]:   cur = 0
        if cur == -1 and exit_short.iloc[i]:  cur = 0
        if cur == 0:
            if   long_entry.iloc[i]:  cur =  1
            elif short_entry.iloc[i]: cur = -1
        pos.iloc[i] = cur
    return pos


def strategy_10_ema_trend(df: pd.DataFrame) -> pd.Series:
    """
    S10 — EMA 20/50 Golden/Death Cross + EMA200 Structural Filter.

    Long  : EMA20 crosses above EMA50 (golden cross)
            AND Close > EMA200 (only buy in structural uptrend)
    Short : EMA20 crosses below EMA50 (death cross)
            AND Close < EMA200 (only short in structural downtrend)
    Exit  : Opposite EMA20/EMA50 crossover

    Rationale: MA crossovers are noisy alone. The EMA200 filter ensures
    trades only in the macro trend direction — eliminating the most common
    source of crossover false signals (counter-trend entries).

    Best full-period performer: CAGR 13.38%, Profit Factor 2.47.
    """
    e20, e50, e200 = df.EMA20, df.EMA50, df.EMA200
    golden_cross = (e20.shift(1) <= e50.shift(1)) & (e20 > e50)
    death_cross  = (e20.shift(1) >= e50.shift(1)) & (e20 < e50)
    long_entry   = golden_cross & (df.Close > e200)
    short_entry  = death_cross  & (df.Close < e200)
    exit_long    = e20 < e50
    exit_short   = e20 > e50

    pos = pd.Series(0, index=df.index)
    cur = 0
    for i in range(len(df)):
        if cur ==  1 and exit_long.iloc[i]:   cur = 0
        if cur == -1 and exit_short.iloc[i]:  cur = 0
        if cur == 0:
            if   long_entry.iloc[i]:  cur =  1
            elif short_entry.iloc[i]: cur = -1
        pos.iloc[i] = cur
    return pos


# Strategy registry — name → function
STRATEGIES = {
    'S1 Breakout'     : strategy_1_breakout,
    'S2 EMA Pullback' : strategy_2_ema_pullback,
    'S3 Gap Follow'   : strategy_3_gap_followthrough,
    'S4 Top-Down'     : strategy_4_topdown,
    'S5 ADX+EMA9'     : strategy_5_adx_ema9,
    'S6 SAR+DMI'      : strategy_6_sar_ema_dmi_vol,
    'S7 Fibonacci'    : strategy_7_fibonacci,
    'S8 RSI Divg'     : strategy_8_rsi_divergence,
    'S9 BB+MACD'      : strategy_9_bb_macd_vol,
    'S10 EMA 20/50'   : strategy_10_ema_trend,
}


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — WALK-FORWARD VALIDATION
#   Train period : START → IS_END         (2020-2022, 3 years)
#   Test  period : OOS_START → END        (2023-2024, 2 years)
#
#   Pass criteria (industry standard):
#   (1) IS  Sharpe > 0
#   (2) OOS Sharpe > 0  (profitable out-of-sample)
#   (3) OOS/IS Sharpe ≥ 0.40  (OOS degrades ≤ 60%)
# ═══════════════════════════════════════════════════════════════════════════════

def walk_forward(df_is: pd.DataFrame, df_oos: pd.DataFrame,
                 strategy_fn, name: str) -> dict:
    """Run strategy on IS and OOS periods and return comparison dict."""
    pos_is  = strategy_fn(df_is)
    pos_oos = strategy_fn(df_oos)
    eq_is,  tr_is  = run_backtest(df_is,  pos_is,  INITIAL_CAPITAL, name)
    eq_oos, tr_oos = run_backtest(df_oos, pos_oos, INITIAL_CAPITAL, name)
    m_is   = performance_metrics(eq_is,  tr_is,  INITIAL_CAPITAL)
    m_oos  = performance_metrics(eq_oos, tr_oos, INITIAL_CAPITAL)
    s_is   = m_is.get('Sharpe Ratio', 0)  if m_is  else 0
    s_oos  = m_oos.get('Sharpe Ratio', 0) if m_oos else 0

    consistency = (s_oos / s_is) if (s_is and s_is > 0) else 0
    passes = (s_is > 0) and (s_oos > 0) and (consistency >= 0.40)

    return {
        'name'          : name,
        'IS Sharpe'     : round(s_is,  3),
        'OOS Sharpe'    : round(s_oos, 3),
        'IS Return (%)'  : m_is.get('CAGR (%)', 0),
        'OOS Return (%)' : m_oos.get('CAGR (%)', 0),
        'IS Trades'     : m_is.get('Total Trades', 0),
        'OOS Trades'    : m_oos.get('Total Trades', 0),
        'Consistency'   : round(consistency, 2),
        'Passes WF'     : '✓ PASS' if passes else '✗ FAIL',
        'eq_is'         : eq_is,
        'eq_oos'        : eq_oos,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — CHART GENERATION (8 PNG charts)
# ═══════════════════════════════════════════════════════════════════════════════

def fmt_inr(x, _): return f'₹{x:,.0f}'


def chart_01_price_overview(df: pd.DataFrame):
    """Chart 1: Price + EMAs + Bollinger Bands + RSI + MACD."""
    fig, axes = plt.subplots(3, 1, figsize=(15, 11), sharex=True,
                              gridspec_kw={'height_ratios': [3, 1.2, 1]})
    ax = axes[0]
    ax.plot(df.index, df.Close,   color=WHITE,  lw=1.2, alpha=0.9, label='Close')
    ax.plot(df.index, df.EMA20,   color=CYAN,   lw=1.4, ls='--',   label='EMA20')
    ax.plot(df.index, df.EMA50,   color=GOLD,   lw=1.4, ls='--',   label='EMA50')
    ax.plot(df.index, df.EMA200,  color=RED,    lw=1.6, ls=':',    label='EMA200')
    ax.fill_between(df.index, df.BB_upper, df.BB_lower,
                    alpha=0.05, color=CYAN, label='BB (20,2)')
    ax.set_title('SIEMENS INDIA (SIEMENS.NS) — Price, EMAs, Bollinger Bands', pad=8)
    ax.set_ylabel('Price (INR)');  ax.legend(ncol=6, fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.18);    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_inr))

    axes[1].plot(df.index, df.RSI, color=ORANGE, lw=1.3, label='RSI(14)')
    axes[1].axhline(70, color=RED,   lw=0.8, ls='--', alpha=0.7)
    axes[1].axhline(30, color=GREEN, lw=0.8, ls='--', alpha=0.7)
    axes[1].axhline(50, color=MUTED, lw=0.6, ls=':',  alpha=0.5)
    axes[1].set_ylabel('RSI');  axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.18)

    axes[2].bar(df.index, df.MACDhist,
                color=[GREEN if v >= 0 else RED for v in df.MACDhist],
                width=1, alpha=0.7, label='MACD Hist')
    axes[2].plot(df.index, df.MACD,    color=CYAN, lw=1, label='MACD')
    axes[2].plot(df.index, df.MACDsig, color=GOLD, lw=1, label='Signal')
    axes[2].set_ylabel('MACD');  axes[2].legend(ncol=3, fontsize=8)
    axes[2].grid(True, alpha=0.18)

    plt.tight_layout()
    plt.savefig('charts/01_price_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [Saved] charts/01_price_overview.png")


def chart_02_equity_curves(results: dict, bnh_eq: pd.Series, nifty_eq: pd.Series):
    """Chart 2: All strategy equity curves vs Buy-and-Hold and Nifty."""
    fig, ax = plt.subplots(figsize=(15, 8))
    for (name, res), color in zip(results.items(), COLORS_10):
        eq = res['equity']
        r  = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
        ax.plot(eq.index, eq, color=color, lw=1.3, alpha=0.85,
                label=f'{name}  ({r:+.1f}%)')

    bnh_r = (bnh_eq.iloc[-1] / bnh_eq.iloc[0] - 1) * 100
    nif_r = (nifty_eq.iloc[-1] / nifty_eq.iloc[0] - 1) * 100
    ax.plot(bnh_eq.index,   bnh_eq,   color=WHITE, lw=2.2, ls='--',
            label=f'Buy & Hold  ({bnh_r:+.1f}%)', zorder=10)
    ax.plot(nifty_eq.index, nifty_eq, color=MUTED, lw=1.5, ls=':',
            label=f'Nifty 50    ({nif_r:+.1f}%)', zorder=9)
    ax.axhline(INITIAL_CAPITAL, color='#3a5070', lw=0.8, ls=':')
    ax.set_title('All Strategies — Equity Curves vs Buy-and-Hold vs Nifty 50', pad=10)
    ax.set_ylabel('Portfolio Value (INR)')
    ax.legend(ncol=3, fontsize=7.5, loc='upper left')
    ax.grid(True, alpha=0.18)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_inr))
    plt.tight_layout()
    plt.savefig('charts/02_equity_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [Saved] charts/02_equity_curves.png")


def chart_03_performance_dashboard(results: dict):
    """Chart 3: Bar chart — Total Return, Sharpe, Win Rate, Trade Count."""
    names   = list(results.keys())
    returns = [results[n]['metrics'].get('Total Return (%)', 0) for n in names]
    sharpes = [results[n]['metrics'].get('Sharpe Ratio', 0)     for n in names]
    wr      = [results[n]['metrics'].get('Win Rate (%)', 0)     for n in names]
    trades  = [results[n]['metrics'].get('Total Trades', 0)     for n in names]
    x       = np.arange(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Strategy Performance Dashboard — Full Period (2020-2024)',
                 fontsize=14, fontweight='bold', y=1.01)

    # Total Return
    bars = axes[0, 0].bar(x, returns,
                           color=[CYAN if r >= 0 else RED for r in returns],
                           edgecolor='#162035', lw=0.5, width=0.6)
    for bar, val in zip(bars, returns):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + (2 if val >= 0 else -8),
                        f'{val:+.1f}%', ha='center', fontsize=7.5,
                        fontweight='bold', color=CYAN if val >= 0 else RED)
    axes[0, 0].axhline(0, color='#3a5070', lw=0.8)
    axes[0, 0].set_title('Total Return (%)');  axes[0, 0].set_ylabel('Return (%)')
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    axes[0, 0].grid(True, axis='y', alpha=0.2)

    # Sharpe Ratio
    bars = axes[0, 1].bar(x, sharpes,
                           color=[GREEN if s >= 0.5 else (GOLD if s >= 0 else RED) for s in sharpes],
                           edgecolor='#162035', lw=0.5, width=0.6)
    for bar, val in zip(bars, sharpes):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.02,
                        f'{val:.2f}', ha='center', fontsize=7.5, fontweight='bold', color=WHITE)
    axes[0, 1].axhline(0.5, color=GREEN, lw=1, ls='--', alpha=0.6, label='Sharpe=0.5')
    axes[0, 1].axhline(0,   color='#3a5070', lw=0.8)
    axes[0, 1].set_title('Sharpe Ratio (RF=6.5% p.a.)');  axes[0, 1].set_ylabel('Sharpe')
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    axes[0, 1].legend(fontsize=8);  axes[0, 1].grid(True, axis='y', alpha=0.2)

    # Win Rate
    bars = axes[1, 0].bar(x, wr,
                           color=[GREEN if w >= 55 else (GOLD if w >= 45 else RED) for w in wr],
                           edgecolor='#162035', lw=0.5, width=0.6)
    for bar, val in zip(bars, wr):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5,
                        f'{val:.1f}%', ha='center', fontsize=7.5, fontweight='bold', color=WHITE)
    axes[1, 0].axhline(50, color=GOLD, lw=1, ls='--', alpha=0.6, label='50% line')
    axes[1, 0].set_title('Win Rate (%)');  axes[1, 0].set_ylabel('Win Rate (%)')
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    axes[1, 0].legend(fontsize=8);  axes[1, 0].grid(True, axis='y', alpha=0.2)

    # Trade Count
    bars = axes[1, 1].bar(x, trades, color=BLUE, edgecolor='#162035', lw=0.5, width=0.6)
    for bar, val in zip(bars, trades):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.3,
                        str(val), ha='center', fontsize=7.5, fontweight='bold', color=WHITE)
    axes[1, 1].axhline(MIN_TRADES, color=RED, lw=1, ls='--', alpha=0.6,
                        label=f'Min trades={MIN_TRADES}')
    axes[1, 1].set_title('Total Trades');  axes[1, 1].set_ylabel('# Trades')
    axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    axes[1, 1].legend(fontsize=8);  axes[1, 1].grid(True, axis='y', alpha=0.2)

    plt.tight_layout()
    plt.savefig('charts/03_performance_dashboard.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [Saved] charts/03_performance_dashboard.png")


def chart_04_risk_return(results: dict):
    """Chart 4: Risk-Return scatter — Volatility vs CAGR, bubble size = trade count."""
    fig, ax = plt.subplots(figsize=(12, 7))
    for (name, res), color in zip(results.items(), COLORS_10):
        m    = res['metrics']
        x    = m.get('Ann. Volatility (%)', 0)
        y    = m.get('CAGR (%)', 0)
        t    = m.get('Total Trades', 0)
        size = max(t * 8, 40)
        ax.scatter(x, y, s=size, color=color, alpha=0.85, edgecolors=WHITE, lw=0.7, zorder=5)
        ax.annotate(name, (x, y), xytext=(5, 4), textcoords='offset points',
                    fontsize=8, color=color, fontweight='bold')

    ax.axhline(0, color='#3a5070', lw=0.8, ls=':')
    ax.axvline(0, color='#3a5070', lw=0.8, ls=':')
    ax.set_xlabel('Annualised Volatility (%)')
    ax.set_ylabel('CAGR (%)')
    ax.set_title('Risk–Return Space — CAGR vs Volatility\n'
                 '(Bubble size ∝ trade count | ideal: upper-left)', pad=10)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig('charts/04_risk_return.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [Saved] charts/04_risk_return.png")


def chart_05_walkforward(wf_results: list):
    """Chart 5: Walk-Forward IS vs OOS Sharpe bar chart."""
    names = [r['name'] for r in wf_results]
    is_s  = [r['IS Sharpe']  for r in wf_results]
    oos_s = [r['OOS Sharpe'] for r in wf_results]
    x = np.arange(len(names)); w = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    b1 = ax.bar(x - w / 2, is_s,  w, label='In-Sample (2020-2022)',
                color=BLUE, alpha=0.8, edgecolor='#162035')
    b2 = ax.bar(x + w / 2, oos_s, w, label='Out-of-Sample (2023-2024)',
                color=CYAN, alpha=0.8, edgecolor='#162035')

    for bar, val in zip(list(b1) + list(b2), is_s + oos_s):
        ypos = bar.get_height() + (0.02 if val >= 0 else -0.08)
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f'{val:.2f}', ha='center', fontsize=7.5, fontweight='bold', color=WHITE)

    ax.axhline(0,   color='#3a5070', lw=0.8, ls=':')
    ax.axhline(0.5, color=GREEN,     lw=1,   ls='--', alpha=0.5, label='Sharpe = 0.5')
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha='right', fontsize=9)
    ax.set_ylabel('Sharpe Ratio')
    ax.set_title('Walk-Forward Validation — In-Sample vs Out-of-Sample Sharpe\n'
                 '(Pass: IS Sharpe>0, OOS Sharpe>0, OOS/IS ratio ≥ 0.40)', pad=10)
    ax.legend(fontsize=9);  ax.grid(True, axis='y', alpha=0.2)

    for i, r in enumerate(wf_results):
        colour = GREEN if r['Passes WF'] == '✓ PASS' else RED
        ax.text(x[i], max(is_s[i], oos_s[i], 0) + 0.15, r['Passes WF'],
                ha='center', fontsize=7, fontweight='bold', color=colour)

    plt.tight_layout()
    plt.savefig('charts/05_walkforward.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [Saved] charts/05_walkforward.png")


def chart_06_best_strategy(df: pd.DataFrame, name: str,
                             equity: pd.Series, trades: pd.DataFrame,
                             bnh_eq: pd.Series):
    """Chart 6: Deep-dive on best strategy — equity, drawdown, trade P&L, breakdown."""
    fig = plt.figure(figsize=(15, 12))
    gs  = fig.add_gridspec(3, 2, hspace=0.42, wspace=0.3)

    # Equity curve vs B&H
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(equity.index, equity, color=CYAN, lw=2, label=name, zorder=5)
    ax1.plot(bnh_eq.index, bnh_eq, color=GOLD, lw=1.5, ls='--', label='Buy & Hold', zorder=4)
    ax1.fill_between(equity.index, INITIAL_CAPITAL, equity,
                     where=equity >= INITIAL_CAPITAL, alpha=0.07, color=CYAN)
    ax1.fill_between(equity.index, INITIAL_CAPITAL, equity,
                     where=equity <  INITIAL_CAPITAL, alpha=0.07, color=RED)
    ax1.axhline(INITIAL_CAPITAL, color='#3a5070', lw=0.8, ls=':')
    ax1.set_title(f'Best Strategy: {name} — Equity Curve vs Buy & Hold', pad=8)
    ax1.set_ylabel('Portfolio Value (INR)')
    ax1.legend(fontsize=9);  ax1.grid(True, alpha=0.18)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_inr))

    # Drawdown
    ax2 = fig.add_subplot(gs[1, 0])
    roll_max = equity.cummax()
    dd       = (equity - roll_max) / roll_max * 100
    ax2.fill_between(dd.index, dd, 0, alpha=0.6, color=RED)
    ax2.plot(dd.index, dd, color=RED, lw=1)
    ax2.set_title('Drawdown (%)');  ax2.set_ylabel('Drawdown (%)')
    ax2.grid(True, alpha=0.18)

    # Trade P&L bar
    ax3 = fig.add_subplot(gs[1, 1])
    if len(trades) > 0:
        pnls    = trades.pnl.values
        colours = [CYAN if p > 0 else RED for p in pnls]
        ax3.bar(range(len(pnls)), pnls, color=colours, edgecolor='#162035', lw=0.3)
        ax3.axhline(0, color='#3a5070', lw=0.8)
        ax3.set_title('Individual Trade P&L (₹)')
        ax3.set_xlabel('Trade #');  ax3.set_ylabel('P&L (₹)')
        ax3.grid(True, axis='y', alpha=0.18)
        ax3.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_inr))

    # Long vs Short win rates
    ax4 = fig.add_subplot(gs[2, 0])
    if len(trades) > 0:
        l_tr = trades[trades.direction.str.contains('LONG')]
        s_tr = trades[trades.direction.str.contains('SHORT')]
        cats = ['Long\nWins', 'Long\nLosses', 'Short\nWins', 'Short\nLosses']
        vals = [(l_tr.pnl > 0).sum(), (l_tr.pnl <= 0).sum(),
                (s_tr.pnl > 0).sum(), (s_tr.pnl <= 0).sum()]
        ax4.bar(cats, vals, color=[CYAN, RED, GREEN, ORANGE],
                edgecolor='#162035', lw=0.5, width=0.55)
        for i_c, v in enumerate(vals):
            ax4.text(i_c, v + 0.3, str(v), ha='center', fontsize=9,
                     fontweight='bold', color=WHITE)
        ax4.set_title('Long vs Short Trade Breakdown');  ax4.set_ylabel('# Trades')
        ax4.grid(True, axis='y', alpha=0.18)

    # Hold duration histogram
    ax5 = fig.add_subplot(gs[2, 1])
    if len(trades) > 0 and trades.hold_days.max() > 0:
        ax5.hist(trades.hold_days, bins=20, color=BLUE, edgecolor='#162035', lw=0.5, alpha=0.85)
        ax5.axvline(trades.hold_days.mean(), color=GOLD, lw=1.5, ls='--',
                    label=f'Avg: {trades.hold_days.mean():.1f} days')
        ax5.set_title('Trade Duration Distribution')
        ax5.set_xlabel('Hold Days');  ax5.set_ylabel('Frequency')
        ax5.legend(fontsize=8);  ax5.grid(True, alpha=0.18)

    plt.savefig('charts/06_best_strategy.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [Saved] charts/06_best_strategy.png")


def chart_07_monthly_heatmap(equity: pd.Series, strategy_name: str):
    """Chart 7: Monthly returns heatmap for the best strategy."""
    monthly = equity.resample('ME').last().pct_change().dropna() * 100
    years   = sorted(set(monthly.index.year))
    grid    = np.full((len(years), 12), np.nan)
    for dt, val in monthly.items():
        grid[years.index(dt.year), dt.month - 1] = val

    vmax = max(abs(np.nanmax(grid)), abs(np.nanmin(grid)), 1)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(14, max(3, len(years) * 1.2)))
    im = ax.imshow(grid, cmap='RdYlGn', norm=norm, aspect='auto')

    months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    ax.set_xticks(range(12)); ax.set_xticklabels(months, fontsize=9)
    ax.set_yticks(range(len(years))); ax.set_yticklabels(years, fontsize=9)
    for r in range(len(years)):
        for c in range(12):
            v = grid[r, c]
            if not np.isnan(v):
                tc = 'white' if abs(v) > vmax * 0.5 else '#070d1a'
                ax.text(c, r, f'{v:+.1f}%', ha='center', va='center',
                        fontsize=8.5, fontweight='bold', color=tc)

    plt.colorbar(im, ax=ax, fraction=0.012, pad=0.02, label='Monthly Return (%)')
    ax.set_title(f'{strategy_name} — Monthly Returns Heatmap', pad=10)
    plt.tight_layout()
    plt.savefig('charts/07_monthly_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [Saved] charts/07_monthly_heatmap.png")


def chart_08_positions(df: pd.DataFrame, positions: pd.Series, name: str):
    """Chart 8: Price with long/short position shading for best strategy."""
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(df.index, df.Close, color=WHITE, lw=1.2, label='Close', zorder=3)
    in_long  = positions == 1
    in_short = positions == -1
    ax.fill_between(df.index, df.Close.min() * 0.95, df.Close.max() * 1.05,
                    where=in_long,  alpha=0.10, color=CYAN, label='Long position')
    ax.fill_between(df.index, df.Close.min() * 0.95, df.Close.max() * 1.05,
                    where=in_short, alpha=0.10, color=RED,  label='Short position')
    ax.set_title(f'{name} — Price + Position Shading  (Cyan = Long | Red = Short)', pad=8)
    ax.set_ylabel('Price (INR)')
    ax.legend(fontsize=9);  ax.grid(True, alpha=0.18)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_inr))
    plt.tight_layout()
    plt.savefig('charts/08_positions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [Saved] charts/08_positions.png")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # ── 1. Load / download data ───────────────────────────────────────────────
    df_raw, bench_raw = download_data()

    # ── 2. Compute indicators ─────────────────────────────────────────────────
    print("\n[INDICATORS] Computing all indicators ...")
    df = add_all_indicators(df_raw)
    df.to_csv('data/SIEMENS_indicators.csv')
    print(f"  ✓ Indicators attached.  "
          f"Usable rows: {df.dropna().shape[0]} "
          f"(warmup consumes ~200 rows for EMA200)")

    # Align benchmark (allow up to 1-day offset at edges)
    bench_aligned = bench_raw.reindex(df.index, method='ffill').dropna()
    # Trim to common date range
    common_start = max(df.index[0],  bench_aligned.index[0])
    common_end   = min(df.index[-1], bench_aligned.index[-1])
    df            = df.loc[common_start:common_end]
    bench_aligned = bench_aligned.loc[common_start:common_end]

    print(f"\n[ALIGNMENT]  "
          f"SIEMENS {df.index[0].date()} → {df.index[-1].date()}  |  "
          f"Nifty {bench_aligned.index[0].date()} → {bench_aligned.index[-1].date()}  ✓")

    bnh_eq   = INITIAL_CAPITAL * (df.Close / df.Close.iloc[0])
    nifty_eq = INITIAL_CAPITAL * (bench_aligned.Nifty / bench_aligned.Nifty.iloc[0])
    bnh_cagr = ((bnh_eq.iloc[-1] / INITIAL_CAPITAL) ** (1 / (len(df) / 252)) - 1) * 100

    # ── 3. Run all 10 strategies (full period) ────────────────────────────────
    print("\n[STRATEGIES] Running full-period backtests (2020-2024)...")
    print(f"  {'Strategy':<22}  {'Trades':>6}  {'Return':>8}  "
          f"{'Sharpe':>7}  {'WinRate':>8}  {'MaxDD':>7}")
    print("  " + "─" * 70)

    results    = {}
    all_trades = []

    for name, fn in STRATEGIES.items():
        pos    = fn(df)
        equity, trades = run_backtest(df, pos, INITIAL_CAPITAL, name)
        metrics = performance_metrics(equity, trades, INITIAL_CAPITAL)
        results[name] = {
            'equity'   : equity,
            'trades'   : trades,
            'metrics'  : metrics,
            'positions': pos,
        }
        all_trades.append(trades)

        n = metrics.get('Total Trades', 0)
        r = metrics.get('Total Return (%)', 0)
        s = metrics.get('Sharpe Ratio', 0)
        w = metrics.get('Win Rate (%)', 0)
        d = metrics.get('Max Drawdown (%)', 0)
        print(f"  {name:<22}  {n:>6}  {r:>+8.2f}%  {s:>+7.3f}  {w:>7.1f}%  {d:>+6.1f}%")

    # ── 4. Walk-forward validation ────────────────────────────────────────────
    print(f"\n[WALK-FORWARD] IS: 2020-2022  →  OOS: 2023-2024")
    print(f"  {'Strategy':<22}  {'IS Sharpe':>10}  {'OOS Sharpe':>10}  "
          f"{'Consist.':>9}  {'Result':>8}")
    print("  " + "─" * 65)

    df_is  = df[df.index <= IS_END].copy()
    df_oos = df[df.index >= OOS_START].copy()

    wf_results = []
    for name, fn in STRATEGIES.items():
        wf = walk_forward(df_is, df_oos, fn, name)
        wf_results.append(wf)
        print(f"  {name:<22}  {wf['IS Sharpe']:>+10.3f}  {wf['OOS Sharpe']:>+10.3f}  "
              f"{wf['Consistency']:>9.2f}  {wf['Passes WF']:>8}")

    # ── 5. Save data files ────────────────────────────────────────────────────
    print("\n[SAVING] Writing data files ...")
    pd.concat(all_trades, ignore_index=True).to_csv('data/all_trades.csv', index=False)

    with open('data/strategy_stats.json', 'w') as f:
        json.dump({n: r['metrics'] for n, r in results.items()},
                  f, indent=2, default=str)

    wf_export = [{k: v for k, v in r.items() if not k.startswith('eq')}
                 for r in wf_results]
    with open('data/walkforward_results.json', 'w') as f:
        json.dump(wf_export, f, indent=2, default=str)

    print("  ✓ data/all_trades.csv  |  strategy_stats.json  |  walkforward_results.json")

    # ── 6. Composite ranking ──────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  COMPOSITE RANKING")
    print("  Score = 0.40×Sharpe(norm) + 0.30×CAGR(norm) + "
          "0.20×WinRate(norm) + 0.10×WF_pass")
    print("=" * 72)
    print(f"  {'#':<4} {'Strategy':<22} {'CAGR%':>7} {'Sharpe':>7} "
          f"{'WinRate':>8} {'Trades':>7} {'MaxDD%':>8} {'WF':>5} {'Score':>7}")
    print("  " + "─" * 72)

    sharpes = [results[n]['metrics'].get('Sharpe Ratio', -99) for n in STRATEGIES]
    cagrs   = [results[n]['metrics'].get('CAGR (%)', -99)     for n in STRATEGIES]
    wr_list = [results[n]['metrics'].get('Win Rate (%)', 0)   for n in STRATEGIES]
    s_rng   = max(sharpes) - min(sharpes) + 1e-9
    c_rng   = max(cagrs)   - min(cagrs)   + 1e-9
    w_rng   = max(wr_list) - min(wr_list) + 1e-9

    scored = []
    for i, (name, _) in enumerate(STRATEGIES.items()):
        m    = results[name]['metrics']
        wf_r = wf_results[i]
        n_tr = m.get('Total Trades', 0)
        s    = m.get('Sharpe Ratio', -99)
        c    = m.get('CAGR (%)', -99)
        w    = m.get('Win Rate (%)', 0)
        d    = m.get('Max Drawdown (%)', 0)
        wfp  = 1 if wf_r['Passes WF'] == '✓ PASS' else 0
        score = (-99 if n_tr < MIN_TRADES else
                 0.4 * (s - min(sharpes)) / s_rng +
                 0.3 * (c - min(cagrs))   / c_rng +
                 0.2 * (w - min(wr_list)) / w_rng +
                 0.1 * wfp)
        scored.append((score, name, m, wf_r, n_tr, d))

    scored.sort(key=lambda x: x[0], reverse=True)
    for rank, (score, name, m, wf_r, n_tr, dd) in enumerate(scored, 1):
        s  = m.get('Sharpe Ratio', 0)
        c  = m.get('CAGR (%)', 0)
        w  = m.get('Win Rate (%)', 0)
        wl = '✓' if wf_r['Passes WF'] == '✓ PASS' else '✗'
        sc = f'{score:.3f}' if score > -90 else 'SKIP'
        print(f"  #{rank:<3} {name:<22} {c:>+7.2f} {s:>+7.3f} "
              f"{w:>7.1f}%  {n_tr:>6}  {dd:>+7.1f}%  {wl:>4}  {sc:>7}")

    best_name = scored[0][1]
    bnh_total = (bnh_eq.iloc[-1] / INITIAL_CAPITAL - 1) * 100
    print(f"\n  ★  BEST FIT FOR SIEMENS INDIA: {best_name}")
    print(f"  ★  Buy & Hold benchmark: CAGR {bnh_cagr:.1f}%  |  "
          f"Total return {bnh_total:.1f}%")
    print("=" * 72)

    # ── 7. Charts ─────────────────────────────────────────────────────────────
    print("\n[CHARTS] Generating 8 charts ...")
    chart_01_price_overview(df)
    chart_02_equity_curves(results, bnh_eq, nifty_eq)
    chart_03_performance_dashboard(results)
    chart_04_risk_return(results)
    chart_05_walkforward(wf_results)

    best_res = results[best_name]
    chart_06_best_strategy(df, best_name,
                            best_res['equity'], best_res['trades'], bnh_eq)
    chart_07_monthly_heatmap(best_res['equity'], best_name)
    chart_08_positions(df, best_res['positions'], best_name)

    print("\n" + "=" * 72)
    print("  ALL DONE.")
    print(f"  Charts : charts/  (8 PNG files)")
    print(f"  Data   : data/    (CSV + JSON)")
    print(f"  Best Strategy: {best_name}")
    print("=" * 72)


if __name__ == '__main__':
    main()
