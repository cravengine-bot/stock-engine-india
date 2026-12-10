"""Intraday walk-forward on 5-minute candles (Upstox), with intraday (MIS) costs.

Pre-registered rules (no fitting, so no train/test split is needed; all variants are reported):
  Universe   the 200 most traded Nifty 500 stocks (20-day average turnover, known the evening before).
  In play    at 9:30, relative volume of the first 15 minutes vs that stock's own last 20 sessions (rvol15) >= 2.
  Direction  the first 15-minute candle: up candle -> long setup, down candle -> short setup.
  Entry      stop order at the 9:15-9:30 high (long) / low (short), live from 9:30 to 11:30.
  Stop       the other side of the opening range, but never wider than 0.5 x daily ATR(14) and never tighter than
             0.15 x ATR(14).
  Target     2R. Anything still open is squared off at the 15:15 candle's close.
  Ambiguous  a 5-minute candle that touches both stop and target counts as a stop.
Variants:
  ORB_inplay      top 5 stocks by rvol15 each day, both directions
  ORB_inplay_rank same, but longs only if the stock is in the top 30% of the swing factor ranking the night before,
                  shorts only if in the bottom 30%; and longs only when Nifty's 9:15-9:30 move is >= 0, shorts <= 0
  OLD_like_930    old app's plan on the same days: buy above the 9:30 high, +0.75% target, -1.25% stop, all in-play longs
"""
import gzip
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(__file__))
import features as F  # noqa: E402

DATA = os.environ.get('DATA_DIR', 'data')
OUT = os.environ.get('OUT_DIR', 'out')
TOKEN = os.environ.get('UPSTOX_TOKEN', '')
FROM = os.environ.get('I_FROM', '2023-01-01')
TOPN_UNI, TOPN_DAY = 200, 5
HOLDOUT = pd.Timestamp(os.environ.get('HOLDOUT', '2025-01-01'))


def cost_frac_intraday():
    brokerage = 2 * 0.0003                       # 0.03% or Rs 20 per order, whichever is lower (worst case 0.03%)
    stt, txn, sebi, stamp = 0.00025, 2 * 0.0000297, 2 * 0.000001, 0.00003
    gst = 0.18 * (brokerage + txn + sebi)
    slip = 2 * 0.0005                            # stop-order entries slip; 0.05% per side
    return brokerage + stt + txn + sebi + stamp + gst + slip


def keys():
    r = requests.get('https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz', timeout=60)
    allk = json.loads(gzip.decompress(r.content))
    return {x['trading_symbol']: x['instrument_key'] for x in allk if x.get('segment') == 'NSE_EQ'} | \
           {x['trading_symbol']: x['instrument_key'] for x in allk if x.get('segment') == 'NSE_INDEX'}


def m5(key, start, end):
    rows = []
    for a in pd.date_range(start, end, freq='MS'):
        b = min(a + pd.offsets.MonthEnd(0), pd.Timestamp(end))
        url = f'https://api.upstox.com/v3/historical-candle/{requests.utils.quote(key, safe="")}/minutes/5/{b.date()}/{a.date()}'
        for t in range(5):
            r = requests.get(url, headers={'Accept': 'application/json', 'Authorization': f'Bearer {TOKEN}'}, timeout=30)
            if r.status_code == 429:
                time.sleep(2 * (t + 1)); continue
            break
        if not r.ok:
            continue
        rows += r.json().get('data', {}).get('candles', [])
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=['ts', 'o', 'h', 'l', 'c', 'v', 'oi'][:len(rows[0])])
    ts = pd.to_datetime(df.ts).dt.tz_convert('Asia/Kolkata')
    df['date'] = ts.dt.tz_localize(None).dt.normalize()
    df['m'] = ts.dt.hour * 60 + ts.dt.minute
    return df[['date', 'm', 'o', 'h', 'l', 'c', 'v']].sort_values(['date', 'm'])


def fetch_all(syms):
    path = f'{DATA}/m5.parquet'
    if os.path.exists(path):
        return pd.read_parquet(path)
    K = keys()
    end = pd.Timestamp.today().normalize()
    frames = []
    for i, s in enumerate(syms):
        k = K.get(s)
        if not k:
            continue
        d = m5(k, FROM, end)
        if d is not None:
            d['sym'] = s; frames.append(d)
        if i % 20 == 0:
            print('m5', i, len(syms), flush=True)
    nk = K.get('Nifty 50') or 'NSE_INDEX|Nifty 50'
    d = m5(nk, FROM, end)
    if d is not None:
        d['sym'] = 'NIFTY'; frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(path)
    return out


def simulate(bars, side, entry, stop, target, start_m=570, last_entry_m=690, exit_m=915):
    """bars: one day's 5-min candles of one stock (sorted). Returns (gross return, reason) or None if not entered."""
    sgn = 1 if side == 'L' else -1
    entered = False
    for b in bars.itertuples():
        if b.m < start_m:
            continue
        if not entered:
            if b.m > last_entry_m:
                return None
            hit = b.h >= entry if sgn > 0 else b.l <= entry
            if not hit:
                continue
            entered = True
            px = max(entry, b.o) if sgn > 0 else min(entry, b.o)        # gap through the trigger fills worse
            # same candle: if it also reaches the stop, count it as a loss
            if (sgn > 0 and b.l <= stop) or (sgn < 0 and b.h >= stop):
                return sgn * (stop - px) / px, 'stop'
            if target is not None and ((sgn > 0 and b.c >= target) or (sgn < 0 and b.c <= target)):
                return sgn * (target - px) / px, 'target'
            continue
        if (sgn > 0 and b.l <= stop) or (sgn < 0 and b.h >= stop):
            x = min(stop, b.o) if sgn > 0 else max(stop, b.o)
            return sgn * (x - px) / px, 'stop'
        if target is not None and ((sgn > 0 and b.h >= target) or (sgn < 0 and b.l <= target)):
            return sgn * (target - px) / px, 'target'
        if b.m >= exit_m:
            return sgn * (b.c - px) / px, 'time'
    if entered:
        return sgn * (bars.c.iloc[-1] - px) / px, 'time'
    return None


def opening(st, end_m, nbars):
    g = st[st.m < end_m].groupby(['sym', 'date']).agg(o=('o', 'first'), h=('h', 'max'), l=('l', 'min'), c=('c', 'last'),
                                                       v=('v', 'sum'), n=('m', 'count'))
    return g[g.n >= nbars].reset_index()


def main():
    os.makedirs(OUT, exist_ok=True)
    px = pd.read_parquet(f'{DATA}/daily.parquet')
    uni = pd.read_csv(f'{DATA}/universe.csv')
    idx = pd.read_parquet(f'{DATA}/index.parquet')
    p = F.panels(px)
    mkt = F.market(p, idx)
    feats, raw, atr = F.new_features(p, uni, mkt)
    turnover = (p['c'] * p['v']).rolling(20).mean()
    top = turnover.iloc[-1].nlargest(TOPN_UNI).index.tolist()
    fs = sum(feats[k] * w for k, w in {'mom_12_1': 1, 'mom_6_1': 1, 'hi52': 1, 'vs_sec': 1, 'vol_20': -1}.items())
    frank = fs.rank(axis=1, pct=True)
    m5df = fetch_all(top)
    nifty = m5df[m5df.sym == 'NIFTY']
    n15 = nifty[nifty.m < 570].groupby('date').agg(o=('o', 'first'), c=('c', 'last'))
    nmove = (n15.c / n15.o - 1)
    st = m5df[m5df.sym != 'NIFTY']
    g = opening(st, 570, 3)
    g5 = opening(st, 560, 1)
    dates = p['c'].index
    prev = {d: dates[i - 1] for i, d in enumerate(dates) if i > 0}
    def enrich(g, min_rvol=2):
        g['v20'] = g.groupby('sym').v.transform(lambda x: x.shift(1).rolling(20, min_periods=10).mean())
        g['rvol'] = g.v / g.v20
        g['pd'] = g.date.map(prev)
        g = g.dropna(subset=['rvol', 'pd'])
        g['atr'] = [atr.at[d, s] if s in atr.columns else np.nan for d, s in zip(g.pd, g.sym)]
        g['rank'] = [frank.at[d, s] if s in frank.columns else np.nan for d, s in zip(g.pd, g.sym)]
        g['nm'] = g.date.map(nmove)
        g = g[(g.rvol >= min_rvol) & g.atr.notna()]
        g['side'] = np.where(g.c > g.o, 'L', np.where(g.c < g.o, 'S', ''))
        g = g[g.side != '']
        return g

    g5z = enrich(g5.copy(), 1.0)
    g, g5 = enrich(g), enrich(g5)
    day_bars = {k: v for k, v in st.groupby(['sym', 'date'])}
    cost = cost_frac_intraday()

    def run(cands, plan, start_m=570):
        out = []
        for r in cands.itertuples():
            bars = day_bars.get((r.sym, r.date))
            if bars is None:
                continue
            if plan in ('atr10', 'atr25'):
                risk = (0.10 if plan == 'atr10' else 0.25) * r.atr
                e = r.h if r.side == 'L' else r.l
                s, t = (e - risk, None) if r.side == 'L' else (e + risk, None)
            elif plan in ('R', 'close'):
                risk = min(max(r.h - r.l, 0.15 * r.atr), 0.5 * r.atr)
                k = 2 if plan == 'R' else None
                if r.side == 'L':
                    e, s, t = r.h, r.h - risk, (r.h + k * risk if k else None)
                else:
                    e, s, t = r.l, r.l + risk, (r.l - k * risk if k else None)
            else:
                if r.side != 'L':
                    continue
                e = r.h; s, t = e * (1 - 0.0125), e * (1 + 0.0075); risk = e - s
            res = simulate(bars, r.side, e, s, t, start_m=start_m)
            if res is None:
                continue
            gross, why = res
            out.append({'date': r.date, 'sym': r.sym, 'side': r.side, 'gross': gross, 'net': gross - cost,
                        'R': (gross - cost) / (risk / e), 'reason': why, 'rvol': r.rvol})
        return pd.DataFrame(out)

    def summary(t):
        out = {'full': summary1(t)}
        if not t.empty:
            out['dev'] = summary1(t[t.date < HOLDOUT]); out['holdout'] = summary1(t[t.date >= HOLDOUT])
        return out

    def summary1(t):
        if t.empty:
            return {'trades': 0}
        daily = t.groupby('date').net.mean()            # equal capital split across the day's trades
        eq = (1 + daily).cumprod()
        yrs = max((daily.index[-1] - daily.index[0]).days / 365.25, 0.25)
        q = eq.resample('QE').last().pct_change().dropna()
        w, l_ = t.net[t.net > 0].sum(), -t.net[t.net < 0].sum()
        return {'trades': int(len(t)), 'days': int(daily.size), 'win_rate': round(100 * float((t.net > 0).mean()), 1),
                'avg_net_pct': round(100 * float(t.net.mean()), 3), 'avg_R': round(float(t.R.mean()), 3),
                'profit_factor': round(float(w / l_), 2) if l_ > 0 else None,
                'cagr_pct': round(100 * (float(eq.iloc[-1]) ** (1 / yrs) - 1), 1),
                'max_dd_pct': round(100 * float((eq / eq.cummax() - 1).min()), 1),
                'pos_quarters_pct': round(100 * float((q > 0).mean())) if len(q) else None,
                'by_side': {s: round(100 * float(x.net.mean()), 3) for s, x in t.groupby('side')},
                'by_year': {int(y): round(100 * float(x.net.mean()), 3) for y, x in t.groupby(t.date.dt.year)}}

    a = g.sort_values(['date', 'rvol'], ascending=[True, False]).groupby('date').head(TOPN_DAY)
    ok = ((g.side == 'L') & (g['rank'] >= 0.7) & (g.nm >= 0)) | ((g.side == 'S') & (g['rank'] <= 0.3) & (g.nm <= 0))
    b = g[ok].sort_values(['date', 'rvol'], ascending=[True, False]).groupby('date').head(TOPN_DAY)
    results, trades = {}, {}
    z20 = g5z.sort_values(['date', 'rvol'], ascending=[True, False]).groupby('date').head(20)
    a5 = g5.sort_values(['date', 'rvol'], ascending=[True, False]).groupby('date').head(TOPN_DAY)
    runs = [('ORB_inplay', a, 'R', 570), ('ORB_inplay_rank', b, 'R', 570), ('OLD_like_930', a, 'pct', 570),
            # round 2 (pre-registered): hold to the close instead of a 2R target; sides separately; 5-minute range
            ('ORB15_close_both', a, 'close', 570), ('ORB15_close_long', a[a.side == 'L'], 'close', 570),
            ('ORB15_close_short', a[a.side == 'S'], 'close', 570), ('ORB5_close_both', a5, 'close', 560),
            # round 3: faithful to Zarattini, Barbon & Aziz (2024) 'stocks in play' ORB: 5-minute range, top 20 by
            # relative volume (>= 1), stop 10% of ATR from entry (and a wider 25% version), hold to the close
            ('ZBA_ORB5_atr10', z20, 'atr10', 560), ('ZBA_ORB5_atr25', z20, 'atr25', 560)]
    for name, cands, plan, sm in runs:
        t = run(cands, plan, sm)
        trades[name] = t
        results[name] = summary(t)
        print(name, json.dumps(results[name]), flush=True)
    meta = {'from': str(st.date.min().date()), 'to': str(st.date.max().date()), 'stocks': int(st.sym.nunique()),
            'cost_round_trip_pct': round(100 * cost, 3)}
    json.dump({'meta': meta, 'results': results}, open(f'{OUT}/intraday-report.json', 'w'), indent=1, default=str)
    pd.concat(trades, names=['strategy']).to_csv(f'{OUT}/intraday-trades.csv.gz')


if __name__ == '__main__':
    main()
