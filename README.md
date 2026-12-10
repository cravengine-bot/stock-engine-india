# stock-engine-india

A new engine for NSE swing and intraday trade plans, built from scratch.

**Status:** research. Nothing ships to the app until it passes the walk-forward gate below.

## How it works
- **Swing:** each evening, every liquid Nifty 500 stock is ranked against the others (momentum, 52-week high,
  industry strength, low volatility, plus a walk-forward LightGBM ranker). The top 5 (max one per industry) get a plan:
  entry next session, stop 2x ATR, Target 1 at 1.5R (book half, stop to breakeven), Target 2 at 3R, trail, 10-session limit.
  New longs only when Nifty is above its 200-day average and >40% of stocks are above their 50-day average.
- **Intraday:** "stocks in play" opening-range breakout. At 9:30, stocks whose first 15 minutes trade at 2x+ their usual
  volume; trade the breakout of the 9:15-9:30 range in the candle's direction, stop at the other side (capped by ATR),
  target 2R, square off 3:15 PM.

## The gate (out of sample, after costs)
Profit factor > 1.2, profitable in >= 60% of quarters, and better than the old app's rules and Nifty buy-and-hold on
risk-adjusted return. A part that fails is not shown in the app.

## Research
`research/` runs on GitHub Actions (`Research` workflow): downloads data, runs a random-walk leak check, then the
walk-forward backtests, and publishes reports to the `reports` branch.
Secrets: `UPSTOX_TOKEN` (for 5-minute history).

Not investment advice.
