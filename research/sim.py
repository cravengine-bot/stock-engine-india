"""Trade simulation on daily bars, with Indian delivery costs.

Rules that keep it honest:
  * a signal at the close of day t can only enter at the open of day t+1;
  * on a bar that touches both the stop and a target, the stop is assumed to come first;
  * a gap through the stop exits at the open, not at the stop;
  * every trade pays round-trip costs that grow when the stock is less liquid.
"""
import numpy as np
import pandas as pd


def cost_frac(turnover_rs):
    """Round-trip cost as a fraction of trade value for a delivery trade (Dec 2026 rates, discount broker).

    STT 0.1% each side, stamp 0.015% on buy, NSE txn 0.00297% each side + SEBI, GST 18% on txn+brokerage,
    brokerage Rs 20/order on a ~Rs 1 lakh position, DP charge ~Rs 18 per sell, plus slippage per side:
    0.05% above Rs 100 crore daily turnover, 0.10% for Rs 20-100 crore, 0.20% below.
    """
    fixed = 0.002 + 0.00015 + 2 * 0.0000297 + 2 * 0.000001 + 0.00040 + 0.00018
    fixed += 0.18 * (2 * 0.0000297 + 0.0004)
    slip = np.where(turnover_rs > 1e9, 0.0005, np.where(turnover_rs > 2e8, 0.0010, 0.0020))
    return fixed + 2 * slip


class Book:
    def __init__(self, p, atr, turnover):
        self.dates = p['c'].index
        self.syms = list(p['c'].columns)
        self.col = {s: j for j, s in enumerate(self.syms)}
        self.row = {d: i for i, d in enumerate(self.dates)}
        self.O, self.H, self.L, self.C = (p[k].values for k in 'ohlc')
        self.A = atr.values
        self.T = turnover.values

    def trade(self, d, sym, plan):
        """Simulate one long trade signalled at the close of date d. Returns dict or None (no entry)."""
        i, j = self.row[d], self.col[sym]
        n = len(self.dates)
        if i + 1 >= n:
            return None
        O, H, L, C = self.O[:, j], self.H[:, j], self.L[:, j], self.C[:, j]
        c0, a0 = C[i], self.A[i, j]
        e = O[i + 1]
        if not np.isfinite(e) or not np.isfinite(c0) or e <= 0:
            return None
        if plan['kind'] == 'R':
            if not np.isfinite(a0) or a0 <= 0:
                return None
            if e > c0 + plan.get('chase_atr', 1.0) * a0:     # do not chase a big gap up
                return None
            risk = plan['stop_atr'] * a0
            stop, t1, t2 = e - risk, e + plan['t1'] * risk, e + plan['t2'] * risk
        else:  # fixed % plan (old app)
            risk = e * plan['stop_pct'] / 100
            stop, t1, t2 = e - risk, e * (1 + plan['tgt_pct'] / 100), None
        hold = plan['hold']
        legs = []          # (fraction, exit price)
        left, be = 1.0, False
        exit_i, reason = None, 'time'
        for k in range(i + 1, min(i + 1 + hold, n)):
            o, h, l, c = O[k], H[k], L[k], C[k]
            if not np.isfinite(c):
                continue
            if k > i + 1 and o <= stop:                          # gapped through the stop
                legs.append((left, o)); left = 0; exit_i, reason = k, 'gap stop'; break
            if l <= stop:                                        # stop first on ambiguous bars
                legs.append((left, stop)); left = 0; exit_i, reason = k, 'stop' if not be else 'breakeven'; break
            if t2 is None:
                if h >= t1:
                    px_ = max(o, t1) if k > i + 1 else t1
                    legs.append((left, px_)); left = 0; exit_i, reason = k, 'target'; break
            else:
                if not be and h >= t1:
                    legs.append((0.5, t1)); left = 0.5; be = True; stop = e
                    if h >= t2:
                        legs.append((left, t2)); left = 0; exit_i, reason = k, 'target 2'; break
                    continue
                if be and h >= t2:
                    legs.append((left, max(o, t2))); left = 0; exit_i, reason = k, 'target 2'; break
                if be and plan.get('trail_atr'):
                    stop = max(stop, c - plan['trail_atr'] * a0)
        if left > 0:
            k = min(i + hold, n - 1)
            if k == n - 1 and i + hold > n - 1:
                return None                                       # still open at the end of the data
            legs.append((left, C[k])); exit_i = k
        gross = sum(f * (x / e - 1) for f, x in legs)
        cost = float(cost_frac(self.T[i, j] if np.isfinite(self.T[i, j]) else 0))
        net = gross - cost
        return {'date': d, 'sym': sym, 'entry_date': self.dates[i + 1], 'exit_date': self.dates[exit_i],
                'entry': e, 'risk_pct': risk / e, 'gross': gross, 'cost': cost, 'net': net,
                'R': net / (risk / e), 'reason': reason, 'days': exit_i - i}


def run_picks(book, picks, plan):
    """picks: DataFrame with columns date, sym (already ranked and limited per day)."""
    out = [book.trade(d, s, plan) for d, s in zip(picks.date, picks.sym)]
    return pd.DataFrame([t for t in out if t])


def portfolio(trades, slots=10, start_cap=1.0):
    """Equal-capital slots: each trade takes 1/slots of equity at entry if a slot is free; P&L booked at exit."""
    if trades.empty:
        return pd.Series(dtype=float)
    t = trades.sort_values(['entry_date']).reset_index(drop=True)
    open_, eq, curve, taken = [], start_cap, {}, []
    for r in t.itertuples():
        closed = sorted(x for x in open_ if x[0] < r.entry_date)
        for x in closed:
            eq += x[1]; curve[x[0]] = eq
        open_ = [x for x in open_ if x[0] >= r.entry_date]
        if len(open_) >= slots or any(x[2] == r.sym for x in open_):
            continue
        open_.append((r.exit_date, eq / slots * r.net, r.sym)); taken.append(r.Index)
    portfolio.taken = t.loc[taken]
    for x in sorted(open_):
        eq += x[1]; curve[x[0]] = eq
    s = pd.Series(curve).sort_index()
    return s.groupby(level=0).last()


def stats(trades, curve, bench=None):
    if trades.empty:
        return {'trades': 0}
    yrs = max((curve.index[-1] - curve.index[0]).days / 365.25, 0.5)
    daily = curve.resample('B').last().ffill()
    r = daily.pct_change().dropna()
    dd = (daily / daily.cummax() - 1).min()
    q = daily.resample('QE').last().pct_change().dropna()
    wins, losses = trades.net[trades.net > 0].sum(), -trades.net[trades.net < 0].sum()
    out = {
        'trades': int(len(trades)), 'per_year': round(len(trades) / yrs, 1),
        'win_rate': round(100 * float((trades.net > 0).mean()), 1),
        'avg_net_pct': round(100 * float(trades.net.mean()), 3),
        'avg_R': round(float(trades.R.mean()), 3),
        'profit_factor': round(float(wins / losses), 2) if losses > 0 else None,
        'cagr_pct': round(100 * (float(curve.iloc[-1]) ** (1 / yrs) - 1), 2),
        'max_dd_pct': round(100 * float(dd), 1),
        'sharpe': round(float(r.mean() / r.std() * np.sqrt(252)), 2) if r.std() > 0 else None,
        'pos_quarters_pct': round(100 * float((q > 0).mean()), 0) if len(q) else None,
    }
    return out
