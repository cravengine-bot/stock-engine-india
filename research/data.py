"""Daily price data for the research harness.

Universe: current Nifty 500 (NSE archive CSV) with industry labels, plus the current Nifty 100 for the old-app replica.
Prices: Yahoo Finance daily OHLCV via yfinance, auto-adjusted for splits and dividends, ~11 years.
Output: data/daily.parquet (long: date, sym, o, h, l, c, v), data/universe.csv (sym, industry, n100), data/index.parquet.

Known limit: this is today's index membership, so stocks that dropped out of the Nifty 500 are missing in older years
(survivorship bias). It flatters every strategy a little, the old-app replica included, so comparisons stay fair.
"""
import io
import os
import sys
import time

import pandas as pd
import requests

OUT = os.environ.get('DATA_DIR', 'data')
UA = {'User-Agent': 'Mozilla/5.0 (research script)'}
LISTS = {
    'n500': ['https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv',
             'https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv'],
    'n100': ['https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv',
             'https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv'],
}


def fetch_list(key):
    for url in LISTS[key]:
        try:
            r = requests.get(url, headers=UA, timeout=30)
            if r.ok and 'Symbol' in r.text[:500]:
                df = pd.read_csv(io.StringIO(r.text))
                df.columns = [c.strip() for c in df.columns]
                return df
        except Exception as e:  # noqa: BLE001
            print('list fetch failed', url, e, file=sys.stderr)
    raise SystemExit(f'could not fetch {key} list')


def universe():
    n500 = fetch_list('n500')
    n100 = set(fetch_list('n100')['Symbol'].str.strip())
    u = pd.DataFrame({'sym': n500['Symbol'].str.strip(), 'industry': n500['Industry'].str.strip()})
    u['n100'] = u.sym.isin(n100)
    return u


def download(syms, start):
    import yfinance as yf
    frames = []
    for i in range(0, len(syms), 50):
        chunk = syms[i:i + 50]
        for attempt in range(3):
            try:
                d = yf.download([s + '.NS' for s in chunk], start=start, auto_adjust=True, group_by='ticker',
                                progress=False, threads=True)
                break
            except Exception as e:  # noqa: BLE001
                print('retry', i, e, file=sys.stderr)
                time.sleep(5 * (attempt + 1))
        else:
            continue
        for s in chunk:
            t = s + '.NS'
            if t not in d.columns.get_level_values(0):
                continue
            x = d[t].dropna(subset=['Close'])
            if len(x) < 300:
                continue
            frames.append(pd.DataFrame({'date': x.index.tz_localize(None).normalize(), 'sym': s, 'o': x.Open.values,
                                        'h': x.High.values, 'l': x.Low.values, 'c': x.Close.values,
                                        'v': x.Volume.values}))
        print(f'{min(i + 50, len(syms))}/{len(syms)}', flush=True)
    return pd.concat(frames, ignore_index=True)


def index_data(start):
    import yfinance as yf
    out = {}
    for name, t in [('nifty', '^NSEI'), ('vix', '^INDIAVIX')]:
        x = yf.download(t, start=start, auto_adjust=True, progress=False)
        if isinstance(x.columns, pd.MultiIndex):
            x.columns = x.columns.get_level_values(0)
        out[name] = x.Close.rename(name)
    df = pd.concat(out.values(), axis=1)
    df.index = df.index.tz_localize(None).normalize()
    df.index.name = 'date'
    return df.reset_index()


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    start = os.environ.get('START', '2013-01-01')
    u = universe()
    u.to_csv(f'{OUT}/universe.csv', index=False)
    px = download(u.sym.tolist(), start)
    now = pd.Timestamp.now(tz='Asia/Kolkata')
    if now.hour * 60 + now.minute < 16 * 60:          # today's daily bar is still forming: drop it
        px = px[px.date < now.normalize().tz_localize(None)]
    px.to_parquet(f'{OUT}/daily.parquet')
    index_data(start).to_parquet(f'{OUT}/index.parquet')
    print('stocks', px.sym.nunique(), 'rows', len(px), 'from', px.date.min(), 'to', px.date.max())
