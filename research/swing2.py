"""Round 2, swing: low-turnover rank portfolio, idle money in Nifty.

Why: round 1 showed the new ranking has an edge (+0.40%/trade) but ~250 trades a year cost ~10% a year.
Here a stock is held while it stays highly ranked, instead of being sold after a fixed 10 days.

Rules (fixed before running; every variant below is reported):
  * Signals at Friday's close (or the last session of the week); trades at the next session's open.
  * Hold up to K=10 stocks, 10% of the portfolio each, at most 2 per industry.
  * Buy: a stock in the top 10 of the day's ranking that is not held.
  * Sell: a held stock that falls out of the top EXIT_RANK, or closes below its protective stop
    (entry - 3 x ATR(14), checked every session on the close, sold at the next open).
  * Unused slots sit in Nifty (index return minus 0.10% a year for an ETF, 0.05% cost per switch).
  * Costs: sim.cost_frac on every stock round trip.
Periods: DEV = 2017-2024 (used to choose), HOLDOUT = 2025 to the end (looked at once, for the final report).
Variants:
  RANK10_m10   model trained on the 10-day forward rank (round 1 model), exit when out of top 50
  RANK10_m20   model trained on the 20-day forward rank, exit when out of top 50
  RANK10_f     the pre-registered factor score, exit when out of top 50
  RANK10_m20_nostop  as RANK10_m20 without the protective stop
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(__file__))
import features as F  # noqa: E402
import sim  # noqa: E402
from walkforward import NEW_PARAMS, FACTOR, MIN_TURN, quarters, train_mask, fwd_rank  # noqa: E402

DATA = os.environ.get('DATA_DIR', 'data')
OUT = os.environ.get('OUT_DIR', 'out')
HOLDOUT = pd.Timestamp(os.environ.get('HOLDOUT', '2025-01-01'))
PRED = os.environ.get('PRED_DIR', '/tmp')
K, PER_IND, STOP_ATR = 10, 2, 3.0


def model_scores(feats, mkt, liquid, p, hold, cache):
    if os.path.exists(cache):
        return pd.read_parquet(cache)['s']
    X = F.stack(feats, liquid)
    mk = mkt[['n_ma200', 'n_r20', 'breadth', 'vix']].reindex(X.index.get_level_values(0))
    for c in mk.columns:
        X['m_' + c] = mk[c].values.astype(float)
    y = fwd_rank(p, hold).where(liquid).stack(future_stack=True).reindex(X.index)
    dates = X.index.get_level_values(0)
    out = []
    for a, b in quarters(p['c'].index):
        te = (dates >= a) & (dates <= b)
        if not te.any():
            continue
        tr = train_mask(dates, a) & y.notna().values & (dates.dayofyear % 3 == 0)
        m = lgb.train(NEW_PARAMS, lgb.Dataset(X[tr], y[tr]), 300)
        out.append(pd.Series(m.predict(X[te]), index=X.index[te]))
        print('model', hold, 'to', a.date(), flush=True)
    s = pd.concat(out).rename('s')
    s.to_frame().to_parquet(cache)
    return s


def backtest(score, p, atr, turnover, industry, nifty, exit_rank=50, use_stop=True):
    """score: date x sym panel (higher is better, NaN = not eligible). Returns daily equity and trade list."""
    C, O = p['c'], p['o']
    dates = score.index
    nret = nifty.reindex(C.index).ffill().pct_change().fillna(0) - 0.001 / 252
    week = pd.Series(dates.to_period('W'), index=dates)
    rebalance = set(week.index[week.ne(week.shift(-1))])           # last session of each week
    rank = score.rank(axis=1, ascending=False)
    held = {}                                                       # sym -> dict(entry, stop, date, val)
    trades, curve = [], {}
    sleeve = 1.0                                                    # money in Nifty (idle slots)
    pending_sell, pending_buy = set(), []
    idx = list(C.index)
    pos = {d: i for i, d in enumerate(idx)}
    start = pos[dates[0]]
    for i in range(start, len(idx)):
        d = idx[i]
        sleeve *= 1 + nret.iloc[i]
        # 1) orders decided at yesterday's close fill at today's open (positions are buy-and-hold between trades)
        for s in list(pending_sell):
            h = held.pop(s)
            prevc = C[s].iloc[:i].dropna().iloc[-1]
            px_ = O.at[d, s] if np.isfinite(O.at[d, s]) else prevc
            val = h['val'] * px_ / prevc
            half = float(sim.cost_frac(turnover.at[h['date'], s])) / 2
            sleeve += val * (1 - half) * (1 - 0.0005)
            trades.append({'sym': s, 'entry_date': h['date'], 'exit_date': d,
                           'net': px_ / h['entry'] - 1 - 2 * half, 'reason': h.get('why', 'rank')})
        pending_sell = set()
        for s in pending_buy:
            if len(held) >= K or s in held or not np.isfinite(O.at[d, s]):
                continue
            total = sleeve + sum(h['val'] for h in held.values())
            alloc = min(total / K, sleeve)
            half = float(sim.cost_frac(turnover.at[idx[i - 1], s])) / 2
            sleeve -= alloc
            held[s] = {'entry': O.at[d, s], 'date': d, 'stop': O.at[d, s] - STOP_ATR * atr.at[idx[i - 1], s],
                       'val': alloc * (1 - half) * (1 - 0.0005), 'last': O.at[d, s]}
        pending_buy = []
        # 2) mark to market at the close
        for s, h in held.items():
            c = C.at[d, s]
            if np.isfinite(c):
                h['val'] *= c / h['last']; h['last'] = c
        curve[d] = sleeve + sum(h['val'] for h in held.values())
        # 3) decisions at today's close
        if use_stop:
            for s, h in held.items():
                if C.at[d, s] < h['stop']:
                    pending_sell.add(s); h['why'] = 'stop'
        for s, h in held.items():
            h['last'] = C.at[d, s] if np.isfinite(C.at[d, s]) else h['last']
        if d in rebalance and d in rank.index:
            rk = rank.loc[d]
            for s in held:
                if not (rk.get(s, np.inf) <= exit_rank):
                    pending_sell.add(s)
            keep = [s for s in held if s not in pending_sell]
            ind_count = pd.Series([industry.get(s) for s in keep]).value_counts().to_dict()
            for s in rk.dropna().sort_values().index[:K * 3]:
                if len(keep) + len(pending_buy) >= K:
                    break
                if s in held or rk[s] > K:
                    continue
                g = industry.get(s)
                if ind_count.get(g, 0) >= PER_IND:
                    continue
                ind_count[g] = ind_count.get(g, 0) + 1
                pending_buy.append(s)
    return pd.Series(curve), pd.DataFrame(trades)


def perf(curve, trades, nifty, a, b):
    c = curve[(curve.index >= a) & (curve.index <= b)]
    if len(c) < 20:
        return {}
    c = c / c.iloc[0]
    n = nifty.reindex(c.index).ffill(); n = n / n.iloc[0]
    yrs = (c.index[-1] - c.index[0]).days / 365.25
    r, rn = c.pct_change().dropna(), n.pct_change().dropna()
    beta = float(np.cov(r, rn)[0, 1] / rn.var())
    t = trades[(trades.exit_date >= a) & (trades.exit_date <= b)] if not trades.empty else trades
    q = c.resample('QE').last().pct_change().dropna()
    qn = n.resample('QE').last().pct_change().dropna()
    return {'cagr_pct': round(100 * (c.iloc[-1] ** (1 / yrs) - 1), 2),
            'nifty_cagr_pct': round(100 * (n.iloc[-1] ** (1 / yrs) - 1), 2),
            'sharpe': round(float(r.mean() / r.std() * np.sqrt(252)), 2),
            'nifty_sharpe': round(float(rn.mean() / rn.std() * np.sqrt(252)), 2),
            'max_dd_pct': round(100 * float((c / c.cummax() - 1).min()), 1),
            'nifty_max_dd_pct': round(100 * float((n / n.cummax() - 1).min()), 1),
            'alpha_pct_yr': round(100 * 252 * float(r.mean() - beta * rn.mean()), 2), 'beta': round(beta, 2),
            'beat_nifty_quarters_pct': round(100 * float((q - qn.reindex(q.index)).gt(0).mean())),
            'trades': int(len(t)), 'trades_per_year': round(len(t) / yrs, 1),
            'win_rate': round(100 * float((t.net > 0).mean()), 1) if len(t) else None,
            'avg_net_pct': round(100 * float(t.net.mean()), 2) if len(t) else None,
            'stops': int((t.reason == 'stop').sum()) if len(t) else 0}


def main():
    os.makedirs(OUT, exist_ok=True)
    px = pd.read_parquet(f'{DATA}/daily.parquet')
    uni = pd.read_csv(f'{DATA}/universe.csv')
    idx = pd.read_parquet(f'{DATA}/index.parquet')
    p = F.panels(px)
    mkt = F.market(p, idx)
    feats, raw, atr = F.new_features(p, uni, mkt)
    turnover = (p['c'] * p['v']).rolling(20).mean()
    liquid = turnover >= MIN_TURN
    industry = uni.set_index('sym')['industry'].to_dict()
    nifty = mkt['nifty']
    test_from = pd.Timestamp(os.environ.get('TEST_FROM', '2017-01-01'))
    fs = (sum(w * feats[k] for k, w in FACTOR.items()) / len(FACTOR)).where(liquid)
    m10 = model_scores(feats, mkt, liquid, p, 10, f'{PRED}/pred_m10.parquet').unstack()
    m20 = model_scores(feats, mkt, liquid, p, 20, f'{PRED}/pred_m20.parquet').unstack()
    variants = {'RANK10_m10': (m10, True), 'RANK10_m20': (m20, True), 'RANK10_f': (fs, True),
                'RANK10_m20_nostop': (m20, False),
                'RANDOM_control': (pd.DataFrame(np.random.default_rng(7).random(fs.shape), index=fs.index,
                                                columns=fs.columns).where(liquid), True)}
    end = p['c'].index[-1]
    res, all_trades = {}, {}
    for name, (sc, stop) in variants.items():
        sc = sc[sc.index >= test_from].reindex(columns=p['c'].columns)
        curve, tr = backtest(sc, p, atr, turnover, industry, nifty, use_stop=stop)
        res[name] = {'dev': perf(curve, tr, nifty, test_from, HOLDOUT - pd.Timedelta(days=1)),
                     'holdout': perf(curve, tr, nifty, HOLDOUT, end),
                     'full': perf(curve, tr, nifty, test_from, end)}
        all_trades[name] = tr
        curve.rename('equity').to_frame().to_csv(f'{OUT}/swing2-{name}-equity.csv')
        print(name, json.dumps(res[name]), flush=True)
    json.dump({'meta': {'K': K, 'per_industry': PER_IND, 'stop_atr': STOP_ATR, 'exit_rank': 50,
                        'dev': [str(test_from.date()), str((HOLDOUT - pd.Timedelta(days=1)).date())],
                        'holdout': [str(HOLDOUT.date()), str(end.date())]}, 'results': res},
              open(f'{OUT}/swing2-report.json', 'w'), indent=1)
    pd.concat(all_trades, names=['strategy']).to_csv(f'{OUT}/swing2-trades.csv.gz')


if __name__ == '__main__':
    main()
