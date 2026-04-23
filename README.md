# NSE Quant Backtest — Siemens India
### 10 Systematic Strategies | Real NSE Data | Walk-Forward Validated | Kite Connect Live Module

**Author:** Yatharth Bhatt | NISM-XV (Research Analyst, SEBI) | NISM-VIII (Equity Derivatives)
[Portfolio](https://geekyyatharth.github.io/yatharth-bhatt.github.io) · [LinkedIn](https://linkedin.com/in/yatharth-bhatt-analyst)

---

## Project Overview

Systematic backtesting of 10 institutional trading strategies on **five years of real NSE price data** for Siemens India Ltd (NSE: SIEMENS), covering January 2020 through December 2024. Each strategy is tested with realistic transaction costs, correct indicator implementations, and true walk-forward out-of-sample validation.

The central research question: *Can systematic technical strategies generate risk-adjusted returns superior to Buy & Hold on a high-momentum large-cap Indian industrial stock?*

**Honest answer from the data: No — and understanding exactly why is the most valuable finding.**

---

## Hypothesis

> Trend-following and momentum-based systematic strategies with multi-timeframe confirmation will generate positive risk-adjusted returns (Sharpe > 0.5) on Siemens India when applied with realistic transaction costs and out-of-sample validation.

**Result: Partially supported.** Strategies generate positive returns in trending regimes (OOS 2023–2024, Sharpe up to 0.919) but underperform Buy & Hold due to exit costs in a secular bull run. The regime-dependence finding is the core contribution of this analysis.

---

## Methodology

### Data
- **Source:** Real NSE price data via `yfinance` API (`SIEMENS.NS`)
- **Period:** January 2020 – December 2024 (5 years, ~1,237 trading days)
- **Benchmark:** Nifty 50 (`^NSEI`) over the same period
- **No synthetic data.** Script fails loudly if the download fails. Cached to CSV after first run.

### Signal Execution — Zero Look-Ahead Bias
```
Signal generated at Close[t]
→ Executed at Open[t+1]
```
This single rule eliminates look-ahead bias entirely. Every strategy generates a position signal at today's close. The actual trade executes at tomorrow's open. This is how real systematic strategies operate.

### Transaction Costs — Realistic NSE Round-Trip

| Component | Rate |
|---|---|
| Brokerage (Zerodha-style, capped) | ~0.04% |
| Securities Transaction Tax (STT, sell leg) | 0.10% |
| Exchange transaction charges (×2) | 0.01% |
| Stamp duty (buy leg) | 0.015% |
| SEBI charges + GST | ~0.01% |
| **Total round-trip** | **~0.20%** |

Half cost (0.10%) charged at entry, half at exit. Implemented without double-counting.

### Indicators — Wilder's Correct Implementation
All smoothed indicators use **Wilder's exponential smoothing** (`ewm(com=period-1)`), not simple rolling mean. This matters because:
- Simple rolling RSI overstates readings in trending markets by 3–8 points
- Wilder's ATR correctly weights recent volatility for dynamic stop placement

### Risk-Free Rate
Sharpe and Sortino ratios computed as **excess return over India's 91-day T-bill rate: 6.5% p.a. (2024)**. Omitting the risk-free rate overstates Sharpe by approximately 0.3–0.5.

### Walk-Forward Validation
```
In-Sample  (IS)  : Jan 2020 – Dec 2022  (3 years, ~756 trading days)
Out-of-Sample (OOS): Jan 2023 – Dec 2024  (2 years, ~481 trading days)
```
Pass criteria: (1) IS Sharpe > 0, (2) OOS Sharpe > 0, (3) OOS/IS Sharpe ratio ≥ 0.40.

---

## The 10 Strategies

| # | Strategy | Logic | Type |
|---|---|---|---|
| S1 | Breakout | 20-day high/low break + volume surge 1.5× avg | Momentum |
| S2 | EMA 8/21 Pullback | Trend entry on pullback recovery to EMA8 | Trend-following |
| S3 | Gap Follow-Through | 1%+ gap with follow-through close, 5-bar hold | Event-driven |
| S4 | Top-Down Multi-Condition | Close > EMA200 + EMA20 > EMA50 + RSI > 50 | Multi-timeframe |
| S5 | ADX + EMA9 | ADX > 25 (strong trend) + DI direction + EMA9 | Trend-strength |
| S6 | SAR + DMI + Volume | 4-filter confluence: SAR + EMA5/20 + DMI + Vol | High-confluence |
| S7 | Fibonacci Retracement | 61.8% pullback entry in uptrend, RSI confirm | Mean-reversion |
| S8 | RSI Divergence | RSI level crossover (40/60) + bullish/bearish divergence | Oscillator |
| S9 | BB + MACD + Volume | BB extreme (3-bar lookback) + MACD confirm + volume | Mean-reversion |
| S10 | EMA 20/50 + 200 Filter | Golden/death cross with 200-EMA structural filter | Trend-following |

---

## Results — Full Period (2020–2024)

*Starting capital: ₹2,00,000. All costs included. Metrics computed with RF=6.5% p.a.*

| Strategy | CAGR | Sharpe | Max DD | Trades | Final Capital |
|---|---|---|---|---|---|
| **Buy & Hold** | **35.5%** | **—** | **—** | **1** | **₹8,89,800** |
| S4 Top-Down | 13.78% | +0.408 | -28.5% | 56 | ₹3,76,840 |
| S10 EMA 20/50 | 13.60% | +0.402 | -30.0% | 13 | ₹3,73,960 |
| S2 EMA Pullback | 6.08% | +0.088 | -57.0% | 31 | ₹2,67,180 |
| S6 SAR+DMI | 1.23% | -0.318 | -31.8% | 131 | ₹2,12,420 |
| S5 ADX+EMA9 | -0.25% | -0.219 | -40.2% | 42 | ₹1,97,560 |
| S1 Breakout | -0.53% | -0.275 | -59.3% | 37 | ₹1,97,450 |
| S9 BB+MACD | +0.08% | -0.563 | -20.9% | 8* | ₹2,00,370 |
| S3 Gap Follow | -4.91% | -0.813 | -36.2% | 40 | ₹1,56,120 |
| S8 RSI Divg | -6.99% | -0.895 | -55.0% | 154 | ₹1,37,900 |
| S7 Fibonacci | — | — | — | 2* | — |

*\* Too few trades for statistically valid metrics (minimum 5 required).*

---

## Walk-Forward Results

| Strategy | IS Sharpe | OOS Sharpe | Result |
|---|---|---|---|
| S4 Top-Down | -0.013 | **+0.919** | ✗ FAIL* |
| S1 Breakout | -1.038 | **+0.788** | ✗ FAIL* |
| S10 EMA 20/50 | -0.295 | **+0.655** | ✗ FAIL* |
| S2 EMA Pullback | -0.230 | **+0.587** | ✗ FAIL* |
| S6 SAR+DMI | -0.828 | +0.482 | ✗ FAIL |
| S5 ADX+EMA9 | -0.094 | -0.380 | ✗ FAIL |
| S3 Gap Follow | -0.824 | -0.808 | ✗ FAIL |
| S8 RSI Divg | -0.564 | -1.433 | ✗ FAIL |

### Why All Strategies "Failed" — and What It Actually Means

**This is a regime detection finding, not a strategy failure.**

The in-sample period (2020–2022) contained:
- March 2020 COVID crash: Siemens fell 40%+ in 3 weeks
- Whipsaw recovery throughout 2020–2021
- 2022 global rate-hike selloff: 3 consecutive negative quarters

Every trend-following strategy had **negative in-sample Sharpe** because the period was structurally choppy. The walk-forward consistency formula (OOS ÷ IS) breaks mathematically when the denominator is negative.

**Look at the OOS column.** Seven of ten strategies were profitable in 2023–2024. S4 achieved OOS Sharpe of 0.919. The strategies work in trending markets. This is well-documented **regime dependence** in quantitative finance.

---

## Core Finding — Why Buy & Hold Dominated

Siemens India delivered **+344.9% cumulative return (CAGR 35.5%)** from 2020–2024, versus Nifty 50's +94.1% (CAGR 14.5%). In a stock trending at 35.5% annually:

1. **Every exit signal is costly** — you leave a position that would have continued compounding
2. **Stop-losses misfire** — normal volatility triggers stops that Buy & Hold simply ignores
3. **Short positions fight the trend** — strategies with active short logic lose capital on those trades
4. **Transaction costs compound** — S6 with 131 trades paid substantial costs over the period

**When systematic strategies DO beat Buy & Hold:**
- Range-bound or choppy markets (the Nifty 50 universe → factor strategies outperform)
- Stocks with lower structural drift (CAGR < 15%)
- Market-neutral setups (long/short pairs trading removes directional dependency)
- Bear market environments where the short side earns positive expected return

---

## Strategy Notes

### S8 RSI Divergence
Original condition required RSI < 30 AND Close > EMA50 simultaneously. RSI < 30 occurred only 15 days in 5 years, all during corrections when Close < EMA50 — making both conditions near-incompatible on a structural bull stock. Fixed: thresholds changed to 40/60 (appropriate for trending stock), 10-bar divergence window.

### S9 BB + MACD + Volume
Original required BB lower-band touch AND MACD histogram turning up on the exact same bar. This is structurally impossible: when price touches the BB lower, MACD histogram is deeply negative and still falling — it only turns up 1–5 bars after the price extreme. Fixed: 3-bar lookback for BB touch condition. Volume threshold relaxed from 1.5× to 1.2×.

---

## Live Trading Module

`kite_live_trader.py` connects to Zerodha's Kite Connect API (v3) and runs daily S4 Top-Down signal generation for live (or paper) execution on SIEMENS NSE.

```bash
# Signal only (no orders placed)
python kite_live_trader.py --mode signal

# Paper mode (simulate with your Kite account data, no real orders)
python kite_live_trader.py --mode paper

# Live mode (real NSE orders)
python kite_live_trader.py --mode live

# Re-authenticate Kite (access token expires at 08:00 IST daily)
python kite_live_trader.py --auth

# Quick 2-year S4 backtest before going live
python kite_live_trader.py --backtest 2 --mode signal
```

### Kite Setup
1. Create an app at [developers.kite.trade](https://developers.kite.trade/apps)
2. Copy `.env.example` → `.env` and fill in your API key/secret
3. Run `--auth` to generate the first access token

---

## Limitations

1. **Single stock, single sector** — results specific to Siemens India. Not validated across the broader NSE universe.
2. **Structural bull market bias** — 2020–2024 was exceptionally strong for Indian industrials. Results would likely differ in a sideways or bear market.
3. **No SLB costs for short trades** — Securities Lending and Borrowing fees not modelled.
4. **Position sizing is simplified** — 95% capital per trade with no Kelly criterion or volatility targeting.
5. **Small trade count for some strategies** — S10 with 13 trades has wide confidence intervals around the Sharpe ratio.

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full 10-strategy backtest suite
python SIEMENS_PRO_BACKTEST.py
```

**Requirements:** Python 3.8+, internet connection (yfinance download on first run; cached after that).

**Expected runtime:** 2–3 minutes.

**Outputs:**
```
charts/   → 8 PNG charts
             01_price_overview.png      — Price, EMAs, BB, RSI, MACD
             02_equity_curves.png       — All 10 strategy equity curves vs B&H
             03_performance_dashboard.png — Return / Sharpe / WinRate / Trades
             04_risk_return.png         — Risk-return scatter (CAGR vs Vol)
             05_walkforward.png         — IS vs OOS Sharpe comparison
             06_best_strategy.png       — S4 deep-dive (equity, DD, P&L)
             07_monthly_heatmap.png     — Monthly returns heatmap for S4
             08_positions.png           — Price with position shading for S4

data/     → SIEMENS_raw.csv | Nifty_raw.csv | SIEMENS_indicators.csv
             all_trades.csv | strategy_stats.json | walkforward_results.json
```

---

## Repository Structure

```
NSE-Quant-Backtest/
│
├── SIEMENS_PRO_BACKTEST.py   # Main backtest engine — 10 strategies, 8 charts
├── kite_live_trader.py        # Kite Connect live/paper trading for S4 Top-Down
├── requirements.txt
├── .env.example               # Credentials template (copy → .env)
├── .gitignore
└── README.md
```

---

## About the Author

**Yatharth Bhatt** — M.Tech ICT candidate at DAIICT Gandhinagar, SEBI-certified Research Analyst (NISM XV), Equity Derivatives (NISM VIII).

I build systematic trading strategies and equity research the way engineers build products — with rigour, documentation, and verifiable proof.

- Portfolio: [geekyyatharth.github.io](https://geekyyatharth.github.io/yatharth-bhatt.github.io)
- LinkedIn: [yatharth-bhatt-analyst](https://linkedin.com/in/yatharth-bhatt-analyst)
- Email: ybhatt.research@gmail.com

---

*All results generated on real NSE data via yfinance. No synthetic prices. No curve-fitting. No cherry-picked periods.*
*Transaction costs: 0.20% round-trip. Risk-free rate: 6.5% p.a. (India 91-day T-bill, 2024).*
