"""Random-walk test data: with no signal in prices, every strategy must show ~0 gross edge (leak check)."""
import os, sys
import numpy as np, pandas as pd
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
dates = pd.bdate_range('2013-01-01', '2026-12-07')
N = int(os.environ.get('NSYM', 150)); rows = []
for j in range(N):
    r = rng.normal(float(os.environ.get('MU', -0.000162)), 0.018, len(dates)); c = 100 * np.exp(np.cumsum(r))
    o = c * np.exp(rng.normal(0, 0.006, len(dates))); h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.008, len(dates))))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.008, len(dates)))); v = rng.lognormal(14, 0.5, len(dates))
    rows.append(pd.DataFrame({'date': dates, 'sym': f'S{j}', 'o': o, 'h': h, 'l': l, 'c': c, 'v': v}))
pd.concat(rows).to_parquet(f'{out}/daily.parquet')
pd.DataFrame({'sym': [f'S{j}' for j in range(N)], 'industry': [f'I{j%12}' for j in range(N)], 'n100': [j < 100 for j in range(N)]}).to_csv(f'{out}/universe.csv', index=False)
n = 10000 * np.exp(np.cumsum(rng.normal(float(os.environ.get('NMU', 0.0004)), 0.01, len(dates))))
pd.DataFrame({'date': dates, 'nifty': n, 'vix': 15 + rng.normal(0, 2, len(dates))}).to_parquet(f'{out}/index.parquet')
