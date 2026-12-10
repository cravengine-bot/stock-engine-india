"""Walk-forward comparison: old app (replica) vs new engine vs controls, swing trades on daily data.

Protocol (fixed before looking at results):
  * Test periods are calendar quarters from TEST_FROM to the end of the data. Before each quarter the models are
    retrained on all earlier data, with an embargo of 20 trading days so no training label overlaps the test.
  * Every strategy pays the same costs (sim.cost_frac) and uses the same 10-slot portfolio.
  * Every variant run is written to the report, not only the best one.

Strategies:
  OLD   replica of the old app's swing model: Nifty 100, LightGBM "reaches +5% before -8% within 15 days",
        top 3 a day above the top-1% probability cut, fixed +5% / -8% / 15-day plan.
  NEWF  pre-registered factor score (no fitting): mean rank of 12-1 and 6-1 momentum, 52-week-high nearness,
        lead over own industry and low volatility. Nifty 500, liquid, top 5 a day, max 1 per industry, R-plan.
  NEWM  LightGBM regression on the per-day rank of the 10-day forward return, same picks and R-plan as NEWF.
  RAND  5 random liquid stocks a day with the R-plan: shows how much comes from the plan alone.
  NIFTY buy and hold.
Each NEW strategy is run with and without the regime switch (Nifty above its 200-day average and more than 40%
of stocks above their 50-day average).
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

DATA = os.environ.get('DATA_DIR', 'data')
OUT = os.environ.get('OUT_DIR', 'out')
TEST_FROM = os.environ.get('TEST_FROM', '2017-01-01')
EMBARGO = 20
MIN_TURN = float(os.environ.get('MIN_TURN', 2e8))           # Rs 20 crore average daily turnover
R_PLAN = {'kind': 'R', 'stop_atr': 2.0, 't1': 1.5, 't2': 3.0, 'hold': 10, 'chase_atr': 1.0, 'trail_atr': 2.0}
OLD_PLAN = {'kind': 'pct', 'tgt_pct': 5, 'stop_pct': 8, 'hold': 15}
OLD_PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=150, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)
NEW_PARAMS = dict(objective='regression', learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
                  feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7)
FACTOR = {'mom_12_1': 1, 'mom_6_1': 1, 'hi52': 1, 'vs_sec': 1, 'vol_20': -1}


def quarters(dates):
    ds = pd.DatetimeIndex(dates)
    qs = pd.period_range(pd.Timestamp(TEST_FROM), ds.max(), freq='Q')
    return [(q.start_time, q.end_time) for q in qs]


def train_mask(dates, start):
    """Training rows end EMBARGO trading days before the test quarter starts."""
    allds = np.sort(dates.unique())
    k = np.searchsorted(allds, np.datetime64(start)) - EMBARGO
    return dates < allds[max(k, 0)]


def hit_label(p, tgt=5, stop=8, hold=15):
    """1 if, entering at the next open, +tgt% is reached before -stop% within hold sessions (stop first on ties)."""
    O, H, L = p['o'].values, p['h'].values, p['l'].values
    n = len(O)
    e = np.vstack([O[1:], np.full((1, O.shape[1]), np.nan)])
    up, dn = e * (1 + tgt / 100), e * (1 - stop / 100)
    res = np.full(O.shape, np.nan)
    done = np.zeros(O.shape, bool)
    for k in range(1, hold + 1):
        Hk = np.vstack([H[k:], np.full((k, O.shape[1]), np.nan)])
        Lk = np.vstack([L[k:], np.full((k, O.shape[1]), np.nan)])
        s, t = (Lk <= dn) & ~done, (Hk >= up) & ~done
        res[s] = 0; done |= s
        t &= ~s
        res[t] = 1; done |= t
    res[~done & np.isfinite(e)] = 0
    res[n - hold - 1:] = np.nan
    return pd.DataFrame(res, index=p['o'].index, columns=p['o'].columns)


def fwd_rank(p, hold=10):
    """Per-day rank of the return from the next open to the close hold sessions later."""
    r = p['c'].shift(-hold) / p['o'].shift(-1) - 1
    return F.xrank(r)


def pick_top(scores, n, industry=None, per_ind=1):
    """scores: Series indexed by (date, sym). Highest first, n a day, at most per_ind per industry."""
    df = scores.dropna().rename('s').reset_index()
    df = df.sort_values(['date', 's'], ascending=[True, False])
    if industry is not None:
        df['ind'] = df.sym.map(industry)
        df = df[df.groupby(['date', 'ind']).cumcount() < per_ind]
    return df.groupby('date').head(n)[['date', 'sym', 's']]


def evaluate(name, book, picks, plan, results, trades_out):
    tr = sim.run_picks(book, picks, plan)
    curve = sim.portfolio(tr)
    taken = getattr(sim.portfolio, 'taken', tr)
    st = sim.stats(taken, curve)
    # per-year breakdown (portfolio-taken trades only)
    if not taken.empty:
        yearly = taken.groupby(taken.entry_date.dt.year).net.agg(['count', 'mean'])
        st['by_year'] = {int(y): {'trades': int(r['count']), 'avg_net_pct': round(100 * r['mean'], 2)}
                         for y, r in yearly.iterrows()}
    results[name] = st
    trades_out[name] = taken
    print(name, {k: v for k, v in st.items() if k != 'by_year'}, flush=True)
    return curve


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
    book = sim.Book(p, atr, turnover)
    industry = uni.set_index('sym')['industry']
    n100 = set(uni.loc[uni.n100, 'sym'])
    regime = (mkt.n_ma200 > 0) & (mkt.breadth > 0.4)
    qs = quarters(p['c'].index)
    test_start = qs[0][0]
    results, trades = {}, {}
    meta = {'stocks': int(px.sym.nunique()), 'data_from': str(px.date.min().date()), 'data_to': str(px.date.max().date()),
            'test_from': str(test_start.date()), 'quarters': len(qs), 'embargo_days': EMBARGO, 'min_turnover_rs': MIN_TURN,
            'r_plan': R_PLAN, 'old_plan': OLD_PLAN, 'factor': FACTOR}

    # ------------------------------------------------------------------ NEW factor score (no fitting)
    fs = sum(w * feats[k] for k, w in FACTOR.items()) / len(FACTOR)
    fs = fs.where(liquid)
    fs_long = fs.stack().rename('s')
    fs_long = fs_long[fs_long.index.get_level_values(0) >= test_start]
    picks = pick_top(fs_long, 5, industry)
    evaluate('NEWF_all_days', book, picks, R_PLAN, results, trades)
    on = regime.reindex(picks.date).values
    evaluate('NEWF_regime', book, picks[on], R_PLAN, results, trades)

    # ------------------------------------------------------------------ NEW model (walk-forward)
    X = F.stack(feats, liquid)
    mk = mkt[['n_ma200', 'n_r20', 'breadth', 'vix']].reindex(X.index.get_level_values(0))
    for c in mk.columns:
        X['m_' + c] = mk[c].values
    y = fwd_rank(p).where(liquid).stack(future_stack=True).reindex(X.index)
    dates = X.index.get_level_values(0)
    preds = []
    for a, b in qs:
        te = (dates >= a) & (dates <= b)
        if not te.any():
            continue
        tr = train_mask(dates, a) & y.notna().values
        tr &= (dates.dayofyear % 3 == 0)                       # thin overlapping labels, faster training
        m = lgb.train(NEW_PARAMS, lgb.Dataset(X[tr], y[tr]), 300)
        preds.append(pd.Series(m.predict(X[te]), index=X.index[te]))
        print('NEWM trained to', a.date(), int(tr.sum()), flush=True)
    pm = pd.concat(preds)
    picks = pick_top(pm, 5, industry)
    evaluate('NEWM_all_days', book, picks, R_PLAN, results, trades)
    evaluate('NEWM_regime', book, picks[regime.reindex(picks.date).values], R_PLAN, results, trades)
    # blend: average of model and factor ranks
    blend = (pm.groupby(level=0).rank(pct=True) + fs.stack().reindex(pm.index).groupby(level=0).rank(pct=True)) / 2
    picks = pick_top(blend, 5, industry)
    evaluate('BLEND_regime', book, picks[regime.reindex(picks.date).values], R_PLAN, results, trades)

    # ------------------------------------------------------------------ OLD replica (walk-forward)
    cols100 = [s for s in p['c'].columns if s in n100]
    p100 = {k: v[cols100] for k, v in p.items()}
    of = F.old_features(p100, mkt, atr[cols100])
    XO = F.stack(of)
    yo = hit_label(p100).stack(future_stack=True).reindex(XO.index)
    d0 = XO.index.get_level_values(0)
    preds = []
    for a, b in qs:
        te = (d0 >= a) & (d0 <= b)
        if not te.any():
            continue
        tr = train_mask(d0, a) & yo.notna().values
        m = lgb.train(OLD_PARAMS, lgb.Dataset(XO[tr], yo[tr]), 300)
        ptr = m.predict(XO[tr])
        thr = float(np.quantile(ptr[-min(len(ptr), 25000):], 0.99))   # old app kept the top 1%
        pt = pd.Series(m.predict(XO[te]), index=XO.index[te])
        preds.append(pt[pt >= thr])
        print('OLD trained to', a.date(), int(tr.sum()), 'thr', round(thr, 3), flush=True)
    po = pd.concat(preds)
    picks = pick_top(po, 3)
    evaluate('OLD_replica', book, picks, OLD_PLAN, results, trades)

    # ------------------------------------------------------------------ controls
    rng = np.random.default_rng(7)
    rs = pd.DataFrame(rng.random(liquid.shape), index=liquid.index, columns=liquid.columns).where(liquid)
    rs = rs.stack().rename('s')
    rs = rs[rs.index.get_level_values(0) >= test_start]
    evaluate('RANDOM_Rplan', book, pick_top(rs, 5, industry), R_PLAN, results, trades)
    nifty = mkt.nifty[mkt.index >= test_start].dropna()
    yrs = (nifty.index[-1] - nifty.index[0]).days / 365.25
    r = nifty.pct_change().dropna()
    results['NIFTY_buy_hold'] = {'cagr_pct': round(100 * ((nifty.iloc[-1] / nifty.iloc[0]) ** (1 / yrs) - 1), 2),
                                 'max_dd_pct': round(100 * float((nifty / nifty.cummax() - 1).min()), 1),
                                 'sharpe': round(float(r.mean() / r.std() * np.sqrt(252)), 2)}

    json.dump({'meta': meta, 'results': results}, open(f'{OUT}/swing-report.json', 'w'), indent=1, default=str)
    pd.concat({k: v for k, v in trades.items()}, names=['strategy']).to_csv(f'{OUT}/swing-trades.csv.gz')
    print(json.dumps(results, indent=1, default=str))


if __name__ == '__main__':
    main()
