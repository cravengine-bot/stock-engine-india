"""Features known at the close of day t. Every trade they produce enters at the open of day t+1 or later.

Two feature sets:
  NEW  - cross-sectional factors (momentum, 52-week high, reversal, volatility, volume, sector strength),
         each turned into a per-day rank in [-0.5, 0.5] so the model compares stocks with each other.
  OLD  - a replica of the old app's swing features (raw values, as in scripts/lab-data.mjs of stock-analyser-india).
"""
import numpy as np
import pandas as pd


def panels(px):
    p = {k: px.pivot(index='date', columns='sym', values=k).sort_index() for k in 'ohlcv'}
    return p


def atr(p, n=14):
    pc = p['c'].shift(1)
    tr = np.maximum(p['h'] - p['l'], np.maximum((p['h'] - pc).abs(), (p['l'] - pc).abs()))
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def adx(p, n=14):
    h, l, c = p['h'], p['l'], p['c']
    upm, dnm = h.diff(), -l.diff()
    pdm = upm.where((upm > dnm) & (upm > 0), 0.0)
    ndm = dnm.where((dnm > upm) & (dnm > 0), 0.0)
    a = atr(p, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    ndi = 100 * ndm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def xrank(df):
    """Per-date percentile rank centred on 0."""
    return df.rank(axis=1, pct=True) - 0.5


def market(p, idx):
    nifty = idx.set_index('date')['nifty'].reindex(p['c'].index).ffill()
    vix = idx.set_index('date')['vix'].reindex(p['c'].index).ffill()
    above50 = (p['c'] > p['c'].rolling(50).mean()).where(p['c'].notna())
    breadth = above50.astype(float).mean(axis=1)
    return pd.DataFrame({'nifty': nifty, 'n_ma200': nifty / nifty.rolling(200).mean() - 1,
                         'n_r20': nifty.pct_change(20), 'vix': vix, 'breadth': breadth})


def new_features(p, uni, mkt):
    c, v = p['c'], p['v']
    ret = c.pct_change()
    a = atr(p)
    raw = {
        'mom_12_1': c.shift(21) / c.shift(252) - 1,
        'mom_6_1': c.shift(21) / c.shift(126) - 1,
        'mom_3': c / c.shift(63) - 1,
        'rev_5': c / c.shift(5) - 1,
        'hi52': c / p['h'].rolling(252).max() - 1,
        'vol_20': ret.rolling(20).std(),
        'vol_ratio': ret.rolling(20).std() / ret.rolling(120).std(),
        'atr_pct': a / c,
        'vsurge': v.rolling(5).mean() / v.rolling(50).mean(),
        'ma50': c / c.rolling(50).mean() - 1,
        'ma200': c / c.rolling(200).mean() - 1,
        'rsi': rsi(c),
        'clv': ((c - p['l']) / (p['h'] - p['l'])).rolling(5).mean(),
        'turn': np.log((c * v).rolling(20).mean()),
    }
    # sector strength: industry average 3-month return, and the stock's lead over its industry
    ind = uni.set_index('sym')['industry'].reindex(c.columns)
    m3 = raw['mom_3']
    sec = m3.T.groupby(ind).transform('mean').T
    raw['sec_mom'] = sec
    raw['vs_sec'] = m3 - sec
    feats = {k: xrank(x) for k, x in raw.items()}
    return feats, raw, a


def old_features(p, mkt, a):
    """Replica of the old app's night features for swing (subset that does not need its hand-made scores)."""
    c, h, l, v = p['c'], p['h'], p['l'], p['v']
    nifty = mkt['nifty']
    pct = lambda x: 100 * x  # noqa: E731
    ema = lambda n: c.ewm(span=n, adjust=False).mean()  # noqa: E731
    f = {
        'r1': pct(c / c.shift(1) - 1), 'r5': pct(c / c.shift(5) - 1), 'r20': pct(c / c.shift(20) - 1),
        'r60': pct(c / c.shift(60) - 1), 'r120': pct(c / c.shift(120) - 1),
        'rs20': pct(c / c.shift(20) - 1).sub(pct(nifty / nifty.shift(20) - 1), axis=0),
        'rs60': pct(c / c.shift(60) - 1).sub(pct(nifty / nifty.shift(60) - 1), axis=0),
        'atrPct': pct(a / c), 'rsi': rsi(c), 'adx': adx(p),
        'e20': pct(c / ema(20) - 1), 'e50': pct(c / ema(50) - 1), 'e200': pct(c / ema(200) - 1),
        'hi52': pct(c / h.rolling(252).max() - 1), 'lo52': pct(c / l.rolling(252).min() - 1),
        'dc20': pct(c / h.rolling(20).max() - 1), 'v5_50': v.rolling(5).mean() / v.rolling(50).mean(),
        'rangePos': (c - l.rolling(20).min()) / (h.rolling(20).max() - l.rolling(20).min()),
    }
    f['vix'] = pd.DataFrame(np.repeat(mkt['vix'].values[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns)
    f['n20'] = pd.DataFrame(np.repeat(pct(nifty / nifty.shift(20) - 1).values[:, None], c.shape[1], axis=1),
                            index=c.index, columns=c.columns)
    return f


def stack(feats, mask=None):
    """Dict of date x sym panels -> long DataFrame indexed by (date, sym)."""
    cols = {}
    for k, x in feats.items():
        cols[k] = (x.where(mask) if mask is not None else x).stack(future_stack=True)
    df = pd.DataFrame(cols)
    return df.dropna(how='all')


def extra_features(p, uni, mkt):
    """Round 3 additions from the literature (Gu-Kelly-Xiu 2020, Jensen-Kelly-Pedersen 2023 factor zoo):
    1-month reversal, MAX effect, Amihud illiquidity, idiosyncratic volatility, beta, industry momentum."""
    c, v = p['c'], p['v']
    ret = c.pct_change()
    nret = mkt['nifty'].pct_change()
    ex = ret.sub(nret, axis=0)
    var_n = nret.rolling(60).var()
    beta = ret.apply(lambda s: s.rolling(60).cov(nret)).div(var_n, axis=0)
    raw = {
        'rev_21': c / c.shift(21) - 1,
        'max_21': ret.rolling(21).max(),
        'amihud': (ret.abs() / (c * v)).rolling(21).mean(),
        'ivol_60': ex.rolling(60).std(),
        'beta_60': beta,
        'mom_12_1_vs_ind': None,
    }
    ind = uni.set_index('sym')['industry'].reindex(c.columns)
    m121 = c.shift(21) / c.shift(252) - 1
    raw['ind_mom_12'] = m121.T.groupby(ind).transform('mean').T
    raw['mom_12_1_vs_ind'] = m121 - raw['ind_mom_12']
    return {k: xrank(x) for k, x in raw.items()}, raw
