"""Evening swing scan: publishes tomorrow's swing plan for the app.

Engine = the round-2 winner (see swing2.py): LightGBM ranking of liquid Nifty 500 stocks on the 20-day forward
return, a 10-stock model portfolio, max 2 per industry. On the last session of the week, holdings that fell out
of the top 50 are sold and the top 10 fill free slots. Every session, a holding that closes below its protective
stop (entry - 3 x ATR) is sold at the next open (the tested version with a stop).

State (the model portfolio) lives in plans/state.json on the `plans` branch, so the track record is real and
cannot be rewritten: each run only appends.
Output: plans/latest.json (what the app shows), plans/history.jsonl (one line per session), plans/state.json.
"""
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(__file__))
import features as F  # noqa: E402
import sim  # noqa: E402
from walkforward import NEW_PARAMS, MIN_TURN, fwd_rank, EMBARGO  # noqa: E402

DATA = os.environ.get('DATA_DIR', 'data')
PLANS = os.environ.get('PLANS_DIR', 'plans')
K, PER_IND, STOP_ATR, EXIT_RANK, HOLD = 10, 2, 3.0, 50, 20
FORCE_REBALANCE = os.environ.get('FORCE_REBALANCE') == '1'


def r2(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 2)


def main():
    os.makedirs(PLANS, exist_ok=True)
    px = pd.read_parquet(f'{DATA}/daily.parquet')
    now = pd.Timestamp.now(tz='Asia/Kolkata')
    if now.hour * 60 + now.minute < 16 * 60:                     # before 4 PM IST today's bar is still forming
        px = px[px.date < now.normalize().tz_localize(None)]
    uni = pd.read_csv(f'{DATA}/universe.csv')
    idx = pd.read_parquet(f'{DATA}/index.parquet')
    idx = idx[idx.date <= px.date.max()]
    p = F.panels(px)
    mkt = F.market(p, idx)
    feats, raw, atr = F.new_features(p, uni, mkt)
    turnover = (p['c'] * p['v']).rolling(20).mean()
    liquid = turnover >= MIN_TURN
    industry = uni.set_index('sym')['industry'].to_dict()
    today = p['c'].index[-1]

    # ---- train on every labelled row up to EMBARGO sessions ago, predict today
    X = F.stack(feats, liquid)
    mk = mkt[['n_ma200', 'n_r20', 'breadth', 'vix']].reindex(X.index.get_level_values(0))
    for c in mk.columns:
        X['m_' + c] = mk[c].values.astype(float)
    y = fwd_rank(p, HOLD).where(liquid).stack(future_stack=True).reindex(X.index)
    dates = X.index.get_level_values(0)
    cut = p['c'].index[-(HOLD + EMBARGO)]
    tr = (dates < cut) & y.notna().values & (dates.dayofyear % 3 == 0)
    te = dates == today
    # Round 4 (pre-declared rule passed): average the ranks of 5 seeded models (AVG5).
    score = 0
    for sd in (1, 2, 3, 4, 5):
        params = {**NEW_PARAMS, 'seed': sd, 'deterministic': True, 'force_row_wise': True}
        model = lgb.train(params, lgb.Dataset(X[tr], y[tr]), 300)
        score = score + pd.Series(model.predict(X[te]), index=X.index[te].get_level_values(1)).rank(pct=True) / 5
    score = score.sort_values(ascending=False)
    rank = score.rank(ascending=False)

    # ---- model portfolio
    sp = f'{PLANS}/state.json'
    state = json.load(open(sp)) if os.path.exists(sp) else {'holdings': {}, 'closed': [], 'pending': {}}
    C, O = p['c'], p['o']
    if state.get('last_run') == str(today.date()):
        print('already processed', today.date()); return
    # fill yesterday's pending orders at today's open
    for s, order in list(state['pending'].items()):
        if order['side'] == 'BUY' and s not in state['holdings'] and np.isfinite(O.at[today, s]):
            e = float(O.at[today, s])
            state['holdings'][s] = {'entry': e, 'entry_date': str(today.date()), 'stop': e - STOP_ATR * order['atr'],
                                    'atr': order['atr']}
        elif order['side'] == 'SELL' and s in state['holdings']:
            h = state['holdings'].pop(s)
            x = float(O.at[today, s]) if np.isfinite(O.at[today, s]) else float(C[s].dropna().iloc[-1])
            cost = float(sim.cost_frac(turnover[s].dropna().iloc[-1]))
            state['closed'].append({'sym': s, **h, 'exit': x, 'exit_date': str(today.date()), 'reason': order['reason'],
                                    'net_pct': round(100 * (x / h['entry'] - 1 - cost), 2)})
    state['pending'] = {}
    week = pd.Series(p['c'].index.to_period('W'), index=p['c'].index)
    # last session of the week: tomorrow is in a new week (holidays: Friday may be missing, so compare weekday)
    nxt = today + pd.offsets.BDay(1)
    rebalance = FORCE_REBALANCE or nxt.to_period('W') != week.iloc[-1]
    sells, buys = [], []
    for s, h in state['holdings'].items():
        c = C.at[today, s]
        if np.isfinite(c) and c < h['stop']:
            sells.append((s, 'stop'))
        elif rebalance and not (rank.get(s, np.inf) <= EXIT_RANK):
            sells.append((s, 'rank'))
    if rebalance:
        keep = [s for s in state['holdings'] if s not in dict(sells)]
        ind = pd.Series([industry.get(s) for s in keep]).value_counts().to_dict()
        for s in rank.sort_values().index:
            if len(keep) + len(buys) >= K or rank[s] > K * 3:
                break
            if s in state['holdings'] or rank[s] > K:
                continue
            g = industry.get(s)
            if ind.get(g, 0) >= PER_IND:
                continue
            ind[g] = ind.get(g, 0) + 1
            buys.append(s)
    for s, why in sells:
        state['pending'][s] = {'side': 'SELL', 'reason': why}
    for s in buys:
        state['pending'][s] = {'side': 'BUY', 'atr': float(atr.at[today, s])}

    # ---- the plan the app shows
    def card(s):
        c, a = float(C.at[today, s]), float(atr.at[today, s])
        stop = c - STOP_ATR * a
        return {'sym': s, 'industry': industry.get(s), 'rank': int(rank.get(s, 999)), 'close': r2(c), 'atr': r2(a),
                'entry': {'type': 'next open', 'max_price': r2(c + 0.5 * a),
                          'note': 'Buy at the open; skip if it opens above max_price (do not chase a gap).'},
                'stop': r2(stop), 'risk_pct': r2(100 * (c - stop) / c),
                'targets': {'t1': r2(c + 1.5 * (c - stop)), 't2': r2(c + 3 * (c - stop)),
                            'note': 'Reference levels only. The tested exit is: sell when the stock leaves the top 50 '
                                    '(checked every Friday) or closes below the stop.'},
                'turnover_cr': r2(turnover.at[today, s] / 1e7),
                'why': {k: r2(100 * (raw[k].at[today, s])) for k in ['mom_6_1', 'mom_3', 'hi52', 'vs_sec']}}

    holdings = []
    for s, h in state['holdings'].items():
        c = float(C.at[today, s])
        holdings.append({'sym': s, 'industry': industry.get(s), 'entry': r2(h['entry']), 'entry_date': h['entry_date'],
                         'close': r2(c), 'pnl_pct': r2(100 * (c / h['entry'] - 1)), 'stop': r2(h['stop']),
                         'rank': int(rank.get(s, 999)) if s in rank else None,
                         'action': 'SELL at open' if s in dict(sells) else 'HOLD',
                         'sell_reason': dict(sells).get(s)})
    closed = pd.DataFrame(state['closed'])
    record = {}
    if not closed.empty:
        record = {'trades': int(len(closed)), 'win_rate': r2(100 * (closed.net_pct > 0).mean()),
                  'avg_net_pct': r2(closed.net_pct.mean()), 'since': state.get('started')}
    state.setdefault('started', str(today.date()))
    latest = {
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'data_date': str(today.date()), 'for_session': str(nxt.date()), 'rebalance_day': bool(rebalance),
        'market': {'nifty': r2(mkt.nifty.iloc[-1]), 'nifty_vs_200dma_pct': r2(100 * mkt.n_ma200.iloc[-1]),
                   'breadth_pct': r2(100 * mkt.breadth.iloc[-1]), 'vix': r2(mkt.vix.iloc[-1])},
        'swing': {'buy': [card(s) for s in buys], 'sell': [{'sym': s, 'reason': w} for s, w in sells],
                  'holdings': holdings, 'top20': [{'sym': s, 'rank': int(rank[s]), 'industry': industry.get(s)}
                                                 for s in rank.sort_values().index[:20]],
                  'idle_slots': K - len(state['holdings']) - len(buys) + len(sells),
                  'idle_note': 'Unused slots are kept in a Nifty 50 ETF (as in the backtest).',
                  'track_record': record},
        'backtest': {'source': 'research/swing4.py AVG5 (5-seed average), reports branch', 'unseen_2025_26_cagr_pct': 14.88,
                     'nifty_2025_26_cagr_pct': 4.73, 'dev_2017_24_cagr_pct': 23.35, 'max_drawdown_pct': -51.9,
                     'single_seed_unseen_range_pct': [9.71, 12.9]},
        'disclaimer': 'Model output for education, not investment advice. Backtests do not guarantee future returns.',
    }
    json.dump(latest, open(f'{PLANS}/latest.json', 'w'), indent=1)
    state['last_run'] = str(today.date())
    json.dump(state, open(sp, 'w'), indent=1)
    with open(f'{PLANS}/history.jsonl', 'a') as f:
        f.write(json.dumps({'date': latest['data_date'], 'buy': buys, 'sell': sells,
                            'holdings': list(state['holdings'])}) + '\n')
    print(json.dumps(latest['swing'], indent=1)[:3000])


if __name__ == '__main__':
    main()
