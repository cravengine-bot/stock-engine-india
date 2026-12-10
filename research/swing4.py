"""Round 4, swing: how stable is the round-2 engine, and does averaging several model runs make it steadier?

Same data, rules, costs and 2025-26 holdout as swing2.py. LightGBM is run in deterministic mode.
  SEED_k   the round-2 20-day model with random seed k (k = 1..5): shows the spread caused by randomness alone
  AVG5     the per-day average rank of the 5 seeds (a bagged model), traded with the same rules
Nothing is chosen here: AVG5 is adopted only if it is at least as good as the typical single seed on 2017-24.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(__file__))
import features as F  # noqa: E402
from walkforward import NEW_PARAMS, MIN_TURN, quarters, train_mask, fwd_rank  # noqa: E402
from swing2 import backtest, perf, HOLDOUT, PRED  # noqa: E402

DATA = os.environ.get('DATA_DIR', 'data')
OUT = os.environ.get('OUT_DIR', 'out')
SEEDS = [1, 2, 3, 4, 5]


def seed_scores(feats, mkt, liquid, p, hold=20):
    cache = f'{PRED}/pred_seeds.parquet'
    if os.path.exists(cache):
        return pd.read_parquet(cache)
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
        ds = lgb.Dataset(X[tr], y[tr], free_raw_data=False)
        cols = {}
        for sd in SEEDS:
            prm = {**NEW_PARAMS, 'seed': sd, 'deterministic': True, 'force_row_wise': True}
            cols[f'SEED_{sd}'] = lgb.train(prm, ds, 300).predict(X[te])
        out.append(pd.DataFrame(cols, index=X.index[te]))
        print('seeds to', a.date(), flush=True)
    df = pd.concat(out)
    df.to_parquet(cache)
    return df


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
    end = p['c'].index[-1]
    sc = seed_scores(feats, mkt, liquid, p)
    sc['AVG5'] = sum(sc[c].groupby(level=0).rank(pct=True) for c in sc.columns) / len(SEEDS)
    res = {}
    for name in sc.columns:
        s = sc[name].unstack()
        s = s[s.index >= test_from].reindex(columns=p['c'].columns)
        curve, tr = backtest(s, p, atr, turnover, industry, nifty, use_stop=True)
        res[name] = {'dev': perf(curve, tr, nifty, test_from, HOLDOUT - pd.Timedelta(days=1)),
                     'holdout': perf(curve, tr, nifty, HOLDOUT, end), 'full': perf(curve, tr, nifty, test_from, end)}
        curve.rename('equity').to_frame().to_csv(f'{OUT}/swing4-{name}-equity.csv')
        print(name, json.dumps({k: {m: v[m] for m in ('cagr_pct', 'nifty_cagr_pct', 'sharpe', 'max_dd_pct')} for k, v in res[name].items()}), flush=True)
    singles = [res[f'SEED_{s}'] for s in SEEDS]
    summary = {per: {m: {'min': min(x[per][m] for x in singles), 'median': float(np.median([x[per][m] for x in singles])),
                         'max': max(x[per][m] for x in singles)} for m in ('cagr_pct', 'sharpe', 'max_dd_pct')}
               for per in ('dev', 'holdout', 'full')}
    json.dump({'results': res, 'single_seed_spread': summary}, open(f'{OUT}/swing4-report.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
