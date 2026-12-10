"""Intraday PAPER plans (not proven: in backtests no intraday rule beat costs on unseen 2025-26 data).

Rule tracked (ORB15_close_both from intraday.py, fixed in advance):
  at 9:30, the 200 most traded Nifty 500 stocks whose 9:15-9:30 volume is >= 2x their own 20-session average;
  top 5 by that ratio; long above the 9:15-9:30 high if that candle closed up, short below its low if down;
  stop at the other side of the range (between 0.15x and 0.5x daily ATR), no target, square off at 3:15 PM.

Modes:
  python intraday_scan.py morning   -> plans/intraday_latest.json (today's paper plans)
  python intraday_scan.py settle    -> settles today's paper plans on 5-minute candles, appends
                                       plans/intraday_history.jsonl and updates the live paper record
"""
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(__file__))
import features as F  # noqa: E402
from intraday import keys, cost_frac_intraday, simulate, TOKEN  # noqa: E402

DATA = os.environ.get('DATA_DIR', 'data')
PLANS = os.environ.get('PLANS_DIR', 'plans')
TOPN_UNI, TOPN_DAY = 200, 5
H = lambda: {'Accept': 'application/json', 'Authorization': f'Bearer {TOKEN}'}  # noqa: E731


def candles(key, path):
    r = requests.get(f'https://api.upstox.com/v3/historical-candle/{path}', headers=H(), timeout=30)
    if not r.ok:
        return None
    rows = r.json().get('data', {}).get('candles', [])
    if not rows:
        return None
    df = pd.DataFrame([x[:6] for x in rows], columns=['ts', 'o', 'h', 'l', 'c', 'v'])
    ts = pd.to_datetime(df.ts).dt.tz_convert('Asia/Kolkata')
    df['date'] = ts.dt.tz_localize(None).dt.normalize()
    df['m'] = ts.dt.hour * 60 + ts.dt.minute
    return df.sort_values(['date', 'm'])


def today_bars(key):
    q = requests.utils.quote(key, safe='')
    return candles(key, f'intraday/{q}/minutes/5')


def past_first15(key, start, end):
    q = requests.utils.quote(key, safe='')
    d = candles(key, f'{q}/minutes/5/{end}/{start}')
    if d is None:
        return None
    return d[d.m < 570].groupby('date').v.sum()


def daily_context():
    px = pd.read_parquet(f'{DATA}/daily.parquet')
    px = px[px.date < pd.Timestamp.now(tz='Asia/Kolkata').normalize().tz_localize(None)]   # drop today's partial bar
    uni = pd.read_csv(f'{DATA}/universe.csv')
    p = F.panels(px)
    atr = F.atr(p)
    turnover = (p['c'] * p['v']).rolling(20).mean()
    top = turnover.iloc[-1].nlargest(TOPN_UNI).index.tolist()
    return p, atr.iloc[-1], top, uni.set_index('sym')['industry'].to_dict()


def morning():
    p, atr, top, industry = daily_context()
    K = keys()
    now = pd.Timestamp.now(tz='Asia/Kolkata')
    day = now.normalize().tz_localize(None)
    end = (day - pd.Timedelta(days=1)).date()
    start = (day - pd.Timedelta(days=45)).date()
    rows = []
    for s in top:
        k = K.get(s)
        if not k:
            continue
        t = today_bars(k)
        if t is None:
            continue
        t = t[(t.date == day) & (t.m < 570)]
        if len(t) < 3:
            continue
        hist = past_first15(k, start, end)
        if hist is None or len(hist) < 10:
            continue
        v20 = hist.tail(20).mean()
        o, h, l, c, v = t.o.iloc[0], t.h.max(), t.l.min(), t.c.iloc[-1], t.v.sum()
        rows.append({'sym': s, 'o': o, 'h': h, 'l': l, 'c': c, 'rvol': v / v20, 'atr': float(atr.get(s, np.nan))})
    g = pd.DataFrame(rows)
    plans = []
    if not g.empty:
        g = g[(g.rvol >= 2) & g.atr.notna() & (g.c != g.o)].sort_values('rvol', ascending=False).head(TOPN_DAY)
        for r in g.itertuples():
            risk = min(max(r.h - r.l, 0.15 * r.atr), 0.5 * r.atr)
            long = r.c > r.o
            e = r.h if long else r.l
            plans.append({'sym': r.sym, 'industry': industry.get(r.sym), 'side': 'BUY' if long else 'SELL (short)',
                          'entry_trigger': round(float(e), 2),
                          'stop': round(float(e - risk if long else e + risk), 2),
                          'target': None, 'exit': 'Square off at 3:15 PM',
                          'valid_till': '11:30 AM', 'rvol15': round(float(r.rvol), 1),
                          'range_9_15_to_9_30': [round(float(r.l), 2), round(float(r.h), 2)]})
    out = {'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'session': str(day.date()),
           'status': 'PAPER ONLY - not proven', 'plans': plans,
           'why_paper': 'In 2023-2026 backtests after costs, no intraday rule had a reliable edge on unseen data '
                        '(this rule: +0.04% a trade on 2025-26, about break-even). Tracked live before any real money.',
           'record': json.load(open(f'{PLANS}/intraday_record.json')) if os.path.exists(f'{PLANS}/intraday_record.json') else {}}
    json.dump(out, open(f'{PLANS}/intraday_latest.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def settle():
    lp = f'{PLANS}/intraday_latest.json'
    if not os.path.exists(lp):
        return
    latest = json.load(open(lp))
    if latest.get('settled'):
        return
    K = keys()
    day = pd.Timestamp(latest['session'])
    cost = cost_frac_intraday()
    results = []
    for pl in latest['plans']:
        t = today_bars(K[pl['sym']])
        if t is None:
            continue
        bars = t[t.date == day]
        side = 'L' if pl['side'] == 'BUY' else 'S'
        res = simulate(bars, side, pl['entry_trigger'], pl['stop'], None)
        if res is None:
            pl['result'] = 'not triggered'
            continue
        gross, why = res
        pl['result'] = why
        pl['net_pct'] = round(100 * (gross - cost), 3)
        results.append(pl['net_pct'])
    latest['settled'] = True
    json.dump(latest, open(lp, 'w'), indent=1)
    with open(f'{PLANS}/intraday_history.jsonl', 'a') as f:
        f.write(json.dumps({'session': latest['session'], 'plans': latest['plans']}) + '\n')
    rp = f'{PLANS}/intraday_record.json'
    rec = json.load(open(rp)) if os.path.exists(rp) else {'trades': 0, 'sum_net_pct': 0.0, 'wins': 0, 'since': latest['session']}
    rec['trades'] += len(results)
    rec['sum_net_pct'] = round(rec['sum_net_pct'] + sum(results), 3)
    rec['wins'] += sum(1 for x in results if x > 0)
    rec['avg_net_pct'] = round(rec['sum_net_pct'] / rec['trades'], 3) if rec['trades'] else None
    rec['win_rate'] = round(100 * rec['wins'] / rec['trades'], 1) if rec['trades'] else None
    json.dump(rec, open(rp, 'w'), indent=1)
    print(json.dumps(rec))


if __name__ == '__main__':
    {'morning': morning, 'settle': settle}[sys.argv[1]]()
