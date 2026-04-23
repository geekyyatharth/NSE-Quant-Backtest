"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   SIEMENS INDIA — KITE CONNECT LIVE TRADING MODULE                         ║
║   Strategy: S4 Top-Down Multi-Condition  |  Best OOS Sharpe: 0.919         ║
║   Author  : Yatharth Bhatt  |  NISM Series XV (SEBI)                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

OVERVIEW
--------
Daily live (or paper) trading of SIEMENS.NS on NSE using the S4 Top-Down
strategy via Zerodha's Kite Connect API v3.

S4 Top-Down Logic:
  LONG  : Close > EMA200  AND  EMA20 > EMA50  AND  RSI > 50
  SHORT : Close < EMA200  AND  EMA20 < EMA50  AND  RSI < 50
  FLAT  : Any condition fails

Signal fires at close-of-day → execution at next open.
Run this script after market close (15:30 IST) or before next open.

HOW TO RUN
----------
1. Install dependencies:
       pip install kiteconnect python-dotenv yfinance pandas numpy

2. Create a .env file (copy from .env.example):
       KITE_API_KEY=your_api_key
       KITE_API_SECRET=your_api_secret
       KITE_ACCESS_TOKEN=your_access_token     # refresh daily

3. Paper mode (safe default — simulates without placing real orders):
       python kite_live_trader.py --mode paper

4. Live mode (places real NSE orders):
       python kite_live_trader.py --mode live

5. Signal-only (just print today's signal, no order action):
       python kite_live_trader.py --mode signal

ACCESS TOKEN REFRESH
--------------------
Kite Connect access tokens expire at 08:00 IST each day.
Regenerate with:
    python kite_live_trader.py --auth

This opens the Kite login URL in your browser, asks for the request_token,
and saves the new access_token to .env automatically.

TRADE SIZING
------------
Default: 95% of available_cash / current_price (same as backtest).
Override via environment variable: POSITION_FRAC=0.5 (50%)

RISK CONTROLS
-------------
  • LONG  only when Close > EMA200 (macro uptrend filter)
  • No trade if fewer than 220 historical bars (insufficient indicator warmup)
  • Existing position checked before placing new order (no duplicate fills)
  • All activity logged to logs/kite_trader.log
"""

from __future__ import annotations

import os
import sys
import json
import logging
import argparse
import webbrowser
from   datetime import datetime, date, timedelta
from   pathlib  import Path
from   typing   import Optional

import numpy  as np
import pandas as pd

# ── Optional imports with informative errors ──────────────────────────────────
try:
    from kiteconnect import KiteConnect
except ImportError:
    KiteConnect = None     # handled at runtime

try:
    from dotenv import load_dotenv, set_key
    load_dotenv()
except ImportError:
    def load_dotenv(): pass
    def set_key(f, k, v): pass

try:
    import yfinance as yf
    _YF_AVAILABLE = True
except ImportError:
    _YF_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

TICKER_KITE     = "SIEMENS"       # Kite/NSE symbol
TICKER_YF       = "SIEMENS.NS"   # yfinance symbol (fallback)
EXCHANGE        = "NSE"
PRODUCT         = "CNC"          # Cash-and-Carry (delivery); use MIS for intraday
POSITION_FRAC   = float(os.getenv("POSITION_FRAC", "0.95"))
LOOKBACK_DAYS   = 400            # days of history to fetch for indicator warmup
MIN_BARS        = 220            # EMA200 needs 200+ bars; reject if fewer
ENV_FILE        = ".env"
LOG_DIR         = "logs"

# S4 Top-Down parameters
EMA_FAST        = 20
EMA_SLOW        = 50
EMA_MACRO       = 200
RSI_PERIOD      = 14
RSI_BULL        = 50.0           # RSI must be above this for LONG

# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

Path(LOG_DIR).mkdir(exist_ok=True)
logging.basicConfig(
    level   = logging.INFO,
    format  = '%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt = '%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(f'{LOG_DIR}/kite_trader.log'),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# INDICATOR FUNCTIONS  (Wilder's correct implementations — self-contained)
# ═══════════════════════════════════════════════════════════════════════════════

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI using ewm(com=period-1)."""
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta.clip(upper=0))
    avg_gain = gain.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach EMA20, EMA50, EMA200 and RSI(14) to a OHLCV dataframe.
    Requires at least 200 rows for valid EMA200.
    """
    d = df.copy()
    d['EMA20']  = _ema(d['Close'], EMA_FAST)
    d['EMA50']  = _ema(d['Close'], EMA_SLOW)
    d['EMA200'] = _ema(d['Close'], EMA_MACRO)
    d['RSI']    = _rsi(d['Close'], RSI_PERIOD)
    return d


def s4_signal(row: pd.Series) -> int:
    """
    S4 Top-Down signal for a single bar.

    Returns
    -------
    +1  (LONG)  if Close > EMA200 AND EMA20 > EMA50 AND RSI > 50
    -1  (SHORT) if Close < EMA200 AND EMA20 < EMA50 AND RSI < 50
     0  (FLAT)  otherwise
    """
    if pd.isna(row['EMA200']) or pd.isna(row['RSI']):
        return 0
    if (row['Close'] > row['EMA200'] and
            row['EMA20'] > row['EMA50'] and
            row['RSI'] > RSI_BULL):
        return 1
    if (row['Close'] < row['EMA200'] and
            row['EMA20'] < row['EMA50'] and
            row['RSI'] < RSI_BULL):
        return -1
    return 0


# ═══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_data_kite(kite: "KiteConnect") -> pd.DataFrame:
    """
    Fetch SIEMENS historical OHLCV data from Kite Connect.

    Uses the first instrument token matching SIEMENS on NSE.
    Falls back to yfinance if Kite fetch fails.
    """
    to_date   = date.today()
    from_date = to_date - timedelta(days=LOOKBACK_DAYS)

    # Look up instrument token
    instruments = kite.instruments("NSE")
    token       = next(
        (i['instrument_token'] for i in instruments
         if i['tradingsymbol'] == TICKER_KITE and i['exchange'] == EXCHANGE),
        None,
    )
    if token is None:
        raise ValueError(f"Instrument token not found for {TICKER_KITE}/{EXCHANGE}")

    log.info(f"Fetching Kite historical data  token={token}  "
             f"{from_date} → {to_date}")
    raw = kite.historical_data(
        instrument_token = token,
        from_date        = from_date,
        to_date          = to_date,
        interval         = "day",
        continuous       = False,
    )

    df = pd.DataFrame(raw)
    df.rename(columns={
        'date'  : 'Date',
        'open'  : 'Open',
        'high'  : 'High',
        'low'   : 'Low',
        'close' : 'Close',
        'volume': 'Volume',
    }, inplace=True)
    df['Date'] = pd.to_datetime(df['Date']).dt.date
    df.set_index('Date', inplace=True)
    return df


def fetch_data_yfinance() -> pd.DataFrame:
    """Fallback data source: yfinance."""
    if not _YF_AVAILABLE:
        raise ImportError("yfinance not installed — run: pip install yfinance")
    to_date   = date.today()
    from_date = to_date - timedelta(days=LOOKBACK_DAYS + 30)
    log.info(f"Fetching yfinance data for {TICKER_YF}  "
             f"{from_date} → {to_date}")
    raw = yf.download(TICKER_YF, start=str(from_date), end=str(to_date),
                      auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return raw[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()


# ═══════════════════════════════════════════════════════════════════════════════
# POSITION MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def get_current_position(kite: "KiteConnect") -> int:
    """
    Return current net position for SIEMENS on NSE.

    Returns
    -------
    +1  long  (net_qty > 0)
    -1  short (net_qty < 0)
     0  flat
    """
    try:
        positions = kite.positions()
        net_pos   = positions.get('net', [])
        for pos in net_pos:
            if (pos.get('tradingsymbol') == TICKER_KITE and
                    pos.get('exchange') == EXCHANGE):
                qty = pos.get('quantity', 0)
                if   qty > 0: return  1
                elif qty < 0: return -1
        return 0
    except Exception as exc:
        log.warning(f"Could not fetch positions: {exc}")
        return 0


def get_available_cash(kite: "KiteConnect") -> float:
    """Return available cash (equity + commodity margins)."""
    try:
        margins = kite.margins()
        return float(margins.get('equity', {}).get('available', {})
                     .get('live_balance', 0))
    except Exception as exc:
        log.warning(f"Could not fetch margins: {exc}")
        return 0.0


def get_current_quantity(kite: "KiteConnect") -> int:
    """Return the absolute share count currently held."""
    try:
        positions = kite.positions()
        for pos in positions.get('net', []):
            if (pos.get('tradingsymbol') == TICKER_KITE and
                    pos.get('exchange') == EXCHANGE):
                return abs(pos.get('quantity', 0))
        return 0
    except Exception:
        return 0


# ═══════════════════════════════════════════════════════════════════════════════
# ORDER PLACEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def place_market_order(kite: "KiteConnect",
                       transaction_type: str,
                       quantity: int,
                       tag: str = "s4_topdown") -> Optional[str]:
    """
    Place a market order.

    Parameters
    ----------
    transaction_type : "BUY" or "SELL"
    quantity         : number of shares
    tag              : optional order tag for filtering in Kite console

    Returns
    -------
    order_id (str) on success, None on failure
    """
    try:
        order_id = kite.place_order(
            variety          = kite.VARIETY_REGULAR,
            exchange         = EXCHANGE,
            tradingsymbol    = TICKER_KITE,
            transaction_type = (kite.TRANSACTION_TYPE_BUY
                                if transaction_type == "BUY"
                                else kite.TRANSACTION_TYPE_SELL),
            quantity         = quantity,
            product          = PRODUCT,
            order_type       = kite.ORDER_TYPE_MARKET,
            tag              = tag,
        )
        log.info(f"Order placed  →  {transaction_type}  {quantity}  "
                 f"{TICKER_KITE}  |  order_id={order_id}")
        return str(order_id)
    except Exception as exc:
        log.error(f"Order placement failed: {exc}")
        return None


def execute_signal_change(kite: "KiteConnect",
                           current_pos: int,
                           target_pos:  int,
                           current_qty: int,
                           cash:        float,
                           ltp:         float,
                           mode:        str) -> dict:
    """
    Translate a position change (current_pos → target_pos) into orders.

    Parameters
    ----------
    current_pos : +1, -1, or 0  (what we currently hold)
    target_pos  : +1, -1, or 0  (what the signal wants)
    current_qty : shares currently held (absolute value)
    cash        : available margin/cash
    ltp         : last traded price (for sizing new positions)
    mode        : 'live', 'paper', or 'signal'

    Returns
    -------
    dict with keys: action, orders_placed, details
    """
    actions    = []
    order_ids  = []
    new_qty    = int(cash * POSITION_FRAC / ltp) if ltp > 0 else 0

    # No change needed
    if target_pos == current_pos:
        return {
            'action'        : 'HOLD',
            'current_pos'   : _pos_label(current_pos),
            'target_pos'    : _pos_label(target_pos),
            'orders_placed' : [],
            'details'       : 'Signal unchanged — no action required',
        }

    log.info(f"Signal change  {_pos_label(current_pos)} → {_pos_label(target_pos)}")

    # Step 1: Close existing position
    if current_pos == 1 and current_qty > 0:
        actions.append(f"SELL {current_qty} (close LONG)")
        if mode == 'live':
            oid = place_market_order(kite, "SELL", current_qty, tag="s4_close_long")
            if oid: order_ids.append(oid)

    elif current_pos == -1 and current_qty > 0:
        actions.append(f"BUY {current_qty} (cover SHORT)")
        if mode == 'live':
            oid = place_market_order(kite, "BUY", current_qty, tag="s4_cover_short")
            if oid: order_ids.append(oid)

    # Step 2: Open new position
    if target_pos == 1 and new_qty > 0:
        actions.append(f"BUY {new_qty} @ mkt (open LONG)")
        if mode == 'live':
            oid = place_market_order(kite, "BUY", new_qty, tag="s4_open_long")
            if oid: order_ids.append(oid)

    elif target_pos == -1 and new_qty > 0:
        actions.append(f"SELL {new_qty} @ mkt (open SHORT)")
        if mode == 'live':
            oid = place_market_order(kite, "SELL", new_qty, tag="s4_open_short")
            if oid: order_ids.append(oid)

    return {
        'action'        : ' | '.join(actions),
        'current_pos'   : _pos_label(current_pos),
        'target_pos'    : _pos_label(target_pos),
        'orders_placed' : order_ids,
        'mode'          : mode,
        'details'       : 'PAPER TRADE — no real orders placed' if mode == 'paper' else
                          ('Orders placed via Kite API' if order_ids else 'No orders placed'),
    }


def _pos_label(pos: int) -> str:
    return {1: 'LONG', -1: 'SHORT', 0: 'FLAT'}.get(pos, 'UNKNOWN')


# ═══════════════════════════════════════════════════════════════════════════════
# AUTHENTICATION
# ═══════════════════════════════════════════════════════════════════════════════

def authenticate_kite() -> "KiteConnect":
    """
    Authenticate with Kite Connect and return a ready-to-use KiteConnect instance.

    Reads KITE_API_KEY and KITE_ACCESS_TOKEN from environment / .env file.
    If KITE_ACCESS_TOKEN is missing or expired, prompts user to re-authenticate
    and saves the new access_token to .env.
    """
    if KiteConnect is None:
        raise ImportError(
            "kiteconnect not installed.\n"
            "Run:  pip install kiteconnect\n"
            "Docs: https://kite.trade/docs/connect/v3/"
        )
    api_key    = os.getenv("KITE_API_KEY",    "")
    api_secret = os.getenv("KITE_API_SECRET", "")
    access_tok = os.getenv("KITE_ACCESS_TOKEN", "")

    if not api_key or not api_secret:
        raise EnvironmentError(
            "KITE_API_KEY and KITE_API_SECRET must be set in .env\n"
            "Copy .env.example → .env and fill in your credentials."
        )

    kite = KiteConnect(api_key=api_key)

    if access_tok:
        kite.set_access_token(access_tok)
        # Quick validation
        try:
            kite.profile()
            log.info("Kite authentication successful (existing token)")
            return kite
        except Exception:
            log.warning("Existing access token invalid or expired — re-authenticating")

    # Need fresh access token
    login_url = kite.login_url()
    log.info(f"Opening Kite login URL: {login_url}")
    webbrowser.open(login_url)
    request_token = input("\nPaste the request_token from the redirect URL: ").strip()

    data       = kite.generate_session(request_token, api_secret=api_secret)
    access_tok = data["access_token"]
    kite.set_access_token(access_tok)

    # Save to .env
    set_key(ENV_FILE, "KITE_ACCESS_TOKEN", access_tok)
    log.info("New access_token saved to .env")
    return kite


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRADER FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def run_trader(mode: str = 'paper') -> dict:
    """
    Core daily trading routine.

    Parameters
    ----------
    mode : 'live'   — place real orders via Kite API
           'paper'  — simulate (print actions, no real orders)
           'signal' — print signal only, no order logic

    Returns
    -------
    result dict with full trade decision details
    """
    log.info("=" * 60)
    log.info(f"  KITE LIVE TRADER — mode={mode.upper()}  "
             f"date={date.today()}")
    log.info("=" * 60)

    # ── Connect to Kite ───────────────────────────────────────────────────────
    kite       = None
    use_kite   = (mode in ('live', 'paper'))
    if use_kite or mode == 'signal':
        try:
            kite = authenticate_kite()
        except Exception as exc:
            log.warning(f"Kite authentication failed ({exc}). "
                        "Falling back to yfinance data.")

    # ── Fetch price data ──────────────────────────────────────────────────────
    df_raw = None
    if kite is not None:
        try:
            df_raw = fetch_data_kite(kite)
            log.info(f"Kite data loaded: {len(df_raw)} bars")
        except Exception as exc:
            log.warning(f"Kite data fetch failed ({exc}). Trying yfinance ...")

    if df_raw is None:
        df_raw = fetch_data_yfinance()
        log.info(f"yfinance data loaded: {len(df_raw)} bars")

    if len(df_raw) < MIN_BARS:
        raise ValueError(
            f"Insufficient history: {len(df_raw)} bars < {MIN_BARS} required. "
            "EMA200 needs at least 200 warmup bars."
        )

    # ── Compute indicators ────────────────────────────────────────────────────
    df   = compute_indicators(df_raw)
    last = df.iloc[-1]   # today's (latest) bar

    log.info(f"Latest bar    : {df.index[-1]}")
    log.info(f"Close         : ₹{last['Close']:.2f}")
    log.info(f"EMA20/50/200  : ₹{last['EMA20']:.2f} / "
             f"₹{last['EMA50']:.2f} / ₹{last['EMA200']:.2f}")
    log.info(f"RSI(14)       : {last['RSI']:.2f}")

    # ── Generate S4 signal ────────────────────────────────────────────────────
    signal = s4_signal(last)
    log.info(f"S4 signal     : {_pos_label(signal)}"
             + ("  [macro filter: Close > EMA200 ✓]"
                if signal ==  1 else "")
             + ("  [macro filter: Close < EMA200 ✓]"
                if signal == -1 else "")
             + ("  [conditions not aligned — staying FLAT]"
                if signal ==  0 else ""))

    # ── Signal-only mode ──────────────────────────────────────────────────────
    if mode == 'signal':
        result = {
            'date'      : str(date.today()),
            'close'     : round(float(last['Close']), 2),
            'ema20'     : round(float(last['EMA20']),  2),
            'ema50'     : round(float(last['EMA50']),  2),
            'ema200'    : round(float(last['EMA200']), 2),
            'rsi'       : round(float(last['RSI']),    2),
            'signal'    : _pos_label(signal),
            'signal_int': signal,
            'conditions': {
                'close_above_ema200': bool(last['Close'] > last['EMA200']),
                'ema20_above_ema50' : bool(last['EMA20'] > last['EMA50']),
                'rsi_above_50'      : bool(last['RSI'] > RSI_BULL),
            },
        }
        log.info(f"\n{json.dumps(result, indent=2)}")
        _save_daily_log(result)
        return result

    # ── Get current position & cash ───────────────────────────────────────────
    current_pos = get_current_position(kite) if kite else 0
    current_qty = get_current_quantity(kite)  if kite else 0
    cash        = get_available_cash(kite)    if kite else 200_000.0
    ltp         = float(last['Close'])

    log.info(f"Current pos   : {_pos_label(current_pos)}  qty={current_qty}")
    log.info(f"Available cash: ₹{cash:,.0f}")

    # ── Execute signal change ─────────────────────────────────────────────────
    order_result = execute_signal_change(
        kite, current_pos, signal, current_qty, cash, ltp, mode
    )
    log.info(f"Action        : {order_result['action']}")
    log.info(f"Details       : {order_result['details']}")

    result = {
        'date'         : str(date.today()),
        'close'        : round(ltp, 2),
        'ema20'        : round(float(last['EMA20']),  2),
        'ema50'        : round(float(last['EMA50']),  2),
        'ema200'       : round(float(last['EMA200']), 2),
        'rsi'          : round(float(last['RSI']),    2),
        'signal'       : _pos_label(signal),
        'signal_int'   : signal,
        'current_pos'  : _pos_label(current_pos),
        'cash'         : round(cash, 2),
        **order_result,
    }
    _save_daily_log(result)
    return result


def _save_daily_log(result: dict):
    """Append today's decision to logs/daily_decisions.json."""
    log_file = Path(LOG_DIR) / 'daily_decisions.json'
    history  = []
    if log_file.exists():
        try:
            history = json.loads(log_file.read_text())
        except Exception:
            history = []
    history.append(result)
    log_file.write_text(json.dumps(history, indent=2, default=str))
    log.info(f"Decision logged → {log_file}")


# ═══════════════════════════════════════════════════════════════════════════════
# BACKTEST RUNNER (quick sanity-check on recent 1-year window)
# ═══════════════════════════════════════════════════════════════════════════════

def quick_backtest(lookback_years: int = 2) -> None:
    """
    Run a quick S4 backtest on the last N years using yfinance data.
    Useful for sanity-checking strategy health before live deployment.
    """
    log.info(f"\n[QUICK BACKTEST]  S4 Top-Down  last {lookback_years} years")
    df_raw = fetch_data_yfinance()
    df     = compute_indicators(df_raw)

    cutoff = pd.Timestamp(date.today()) - pd.DateOffset(years=lookback_years)
    df_bt  = df[df.index >= cutoff].copy() if hasattr(df.index[0], 'date') else \
             df[pd.to_datetime(df.index) >= cutoff].copy()

    if len(df_bt) < MIN_BARS:
        log.warning(f"Too few bars ({len(df_bt)}) for backtest. Skipping.")
        return

    # Vectorised S4 signal
    long_cond  = ((df_bt['Close'] > df_bt['EMA200']) &
                  (df_bt['EMA20'] > df_bt['EMA50'])  &
                  (df_bt['RSI']   > RSI_BULL))
    short_cond = ((df_bt['Close'] < df_bt['EMA200']) &
                  (df_bt['EMA20'] < df_bt['EMA50'])  &
                  (df_bt['RSI']   < RSI_BULL))
    pos = pd.Series(
        np.where(long_cond, 1, np.where(short_cond, -1, 0)),
        index=df_bt.index,
    ).shift(1).fillna(0).astype(int)   # next-bar execution

    # Equity curve
    daily_ret     = df_bt['Close'].pct_change()
    strat_ret     = pos * daily_ret
    equity        = (1 + strat_ret).cumprod()
    bnh_equity    = (1 + daily_ret).cumprod()
    total_ret     = (equity.iloc[-1]  - 1) * 100
    bnh_ret       = (bnh_equity.iloc[-1] - 1) * 100
    vol           = strat_ret.std() * np.sqrt(252) * 100
    sharpe        = (strat_ret.mean() - 0.065 / 252) / strat_ret.std() * np.sqrt(252)
    roll_max      = equity.cummax()
    max_dd        = ((equity - roll_max) / roll_max).min() * 100

    log.info(f"  Period        : {df_bt.index[0]} → {df_bt.index[-1]}")
    log.info(f"  S4 Return     : {total_ret:+.2f}%  (BnH: {bnh_ret:+.2f}%)")
    log.info(f"  Sharpe        : {sharpe:.3f}")
    log.info(f"  Max Drawdown  : {max_dd:.2f}%")
    log.info(f"  Ann. Vol      : {vol:.2f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kite Connect live trader for SIEMENS.NS using S4 Top-Down",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        '--mode', choices=['live', 'paper', 'signal'], default='paper',
        help=(
            "live   — place real NSE orders via Kite API\n"
            "paper  — simulate (print actions, no real orders) [default]\n"
            "signal — print today's S4 signal only"
        ),
    )
    p.add_argument(
        '--auth', action='store_true',
        help="Re-authenticate with Kite Connect and refresh access token",
    )
    p.add_argument(
        '--backtest', type=int, default=0, metavar='YEARS',
        help="Run quick S4 backtest on last N years before trading (e.g. --backtest 2)",
    )
    return p


def main():
    parser = build_parser()
    args   = parser.parse_args()

    if args.auth:
        kite = authenticate_kite()
        profile = kite.profile()
        log.info(f"Authenticated as: {profile.get('user_name', 'Unknown')}")
        return

    if args.backtest > 0:
        quick_backtest(lookback_years=args.backtest)

    result = run_trader(mode=args.mode)

    print("\n" + "=" * 55)
    print("  DAILY SIGNAL SUMMARY")
    print("=" * 55)
    for k, v in result.items():
        if k not in ('orders_placed',):
            print(f"  {k:<20}: {v}")
    if result.get('orders_placed'):
        print(f"  {'orders_placed':<20}: {result['orders_placed']}")
    print("=" * 55)


if __name__ == '__main__':
    main()
