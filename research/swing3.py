"""Round 3, swing: ideas from the literature, tested with the same rules, costs and 2025-26 holdout as round 2.

Ideas (each cited in the research note):
  1. More predictors from the empirical asset-pricing literature: 1-month reversal, MAX effect, Amihud illiquidity,
     idiosyncratic volatility, beta, industry momentum (Gu, Kelly & Xiu 2020; Jensen, Kelly & Pedersen 2023).
  2. Ensembles beat single models in those studies: average the per-day ranks of LightGBM models trained on the
     10-, 20- and 60-day forward return and a ridge regression on the 20-day return.
  3. Volatility targeting (Moreira & Muir 2017): scale stock exposure by min(1, 15% / Nifty's 20-day volatility),
     rest in a liquid fund at 6.5% a year, paying 0.2% on every change in exposure. Aims at the deeper drawdowns.
Variants (all reported):
  ENS            ensemble on the extended features, round-2 portfolio rules (top 10, exit outside top 50, 3xATR stop)
  ENS_vt         ENS with volatility targeting
  M20_vt         round-2 model (20-day LightGBM, original features) with volatility targeting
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
from swing2 import backtest, perf, model_scores, HOLDOUT, PRED  # noqa: E402

DATA = os.environ.get('DATA_DIR', 'data')
OUT = os.environ.get('OUT_DIR', 'out')


def ensemble(feats, mkt, liquid, p):
    cache = f'{PRED}/pred_ens.parquet'
    if os.path.exists(cache):
        return pd.read_parquet(cache)['s']
    X = F.stack(feats, liquid)
    mk = mkt[['n_ma200', 'n_r20', 'breadth', 'vix']].reindex(X.index.get_level_values(0))
    for c in mk.columns:
        X['m_' + c] = mk[c].values.astype(float)
    ys = {h: fwd_rank(p, h).where(liquid).stack(future_stack=True).reindex(X.index) for h in (10, 20, 60)}
    dates = X.index.get_level_values(0)
    Xf = X.fillna(0.0)
    out = []
    for a, b in quarters(p['c'].index):
        te = (dates >= a) & (dates <= b)
        if not te.any():
            continue
        base = train_mask(dates, a) & (dates.dayofyear % 3 == 0)
        parts = []
        for h, y in ys.items():
            tr = base & y.notna().values & train_mask(dates, a - pd.Timedelta(days=int(h * 1.5)))
            m = lgb.train(NEW_PARAMS, lgb.Dataset(X[tr], y[tr]), 300)
            parts.append(pd.Series(m.predict(X[te]), index=X.index[te]))
        tr = base & ys[20].notna().values & train_mask(dates, a - pd.Timedelta(days=30))
        A = Xf[tr].values; yv = ys[20][tr].values
        w = np.linalg.solve(A.T @ A + 100.0 * np.eye(A.shape[1]), A.T @ yv)
        parts.append(pd.Series(Xf[te].values @ w, index=X.index[te]))
        rk = [s.groupby(level=0).rank(pct=True) for s in parts]
        out.append(sum(rk) / len(rk))
        print('ensemble to', a.date(), flush=True)
    s = pd.concat(out).rename('s')
    s.to_frame().to_parquet(cache)
    return s


def vol_target(curve, nifty, target=0.15, cash_yr=0.065, switch_cost=0.002):
    r = curve.pct_change().fillna(0)
    nv = nifty.reindex(curve.index).ffill().pct_change().rolling(20).std() * np.sqrt(252)
    w = (target / nv).clip(upper=1.0).shift(1).fillna(1.0)          # decided with yesterday's data
    cash = (1 + cash_yr) ** (1 / 252) - 1
    rr = w * r + (1 - w) * cash - switch_cost * w.diff().abs().fillna(0)
    return (1 + rr).cumprod()


def main():
    os.makedirs(OUT, exist_ok=True)
    px = pd.read_parquet(f'{DATA}/daily.parquet')
    uni = pd.read_csv(f'{DATA}/universe.csv')
    idx = pd.read_parquet(f'{DATA}/index.parquet')
    p = F.panels(px)
    mkt = F.market(p, idx)
    feats, raw, atr = F.new_features(p, uni, mkt)
    xf, _ = F.extra_features(p, uni, mkt)
    turnover = (p['c'] * p['v']).rolling(20).mean()
    liquid = turnover >= MIN_TURN
    industry = uni.set_index('sym')['industry'].to_dict()
    nifty = mkt['nifty']
    test_from = pd.Timestamp(os.environ.get('TEST_FROM', '2017-01-01'))
    end = p['c'].index[-1]
    ens = ensemble({**feats, **xf}, mkt, liquid, p).unstack()
    m20 = model_scores(feats, mkt, liquid, p, 20, f'{PRED}/pred_m20.parquet').unstack()
    res, trades = {}, {}
    curves = {}
    for name, sc in [('ENS', ens), ('M20', m20)]:
        sc = sc[sc.index >= test_from].reindex(columns=p['c'].columns)
        curve, tr = backtest(sc, p, atr, turnover, industry, nifty, use_stop=True)
        curves[name] = (curve, tr)
    for name, (curve, tr), vt in [('ENS', curves['ENS'], False), ('ENS_vt', curves['ENS'], True),
                                  ('M20_vt', curves['M20'], True)]:
        c = vol_target(curve, nifty) if vt else curve
        res[name] = {'dev': perf(c, tr, nifty, test_from, HOLDOUT - pd.Timedelta(days=1)),
                     'holdout': perf(c, tr, nifty, HOLDOUT, end), 'full': perf(c, tr, nifty, test_from, end)}
        trades[name] = tr
        print(name, json.dumps(res[name]), flush=True)
    json.dump({'results': res}, open(f'{OUT}/swing3-report.json', 'w'), indent=1)
    pd.concat(trades, names=['strategy']).to_csv(f'{OUT}/swing3-trades.csv.gz')


if __name__ == '__main__':
    main()
