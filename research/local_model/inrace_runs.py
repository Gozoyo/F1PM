"""Fold runner for inrace_mc: forecasts every whole minute, market alignment, scoring helpers. Used by run_all.py and austin/."""
import sys, pickle, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import inrace_mc as M
from blend import fit_benter_minutes, pool_t
from net import candle_rows
WIN = {'BEL': 'ANT', 'HUN': 'NOR', 'DUT': 'NOR', 'ITA': 'ANT'}
ORDER = ['BEL', 'HUN', 'DUT', 'ITA', 'SPA', 'AZE', 'BAH', 'SIN', 'UNIS']
key = lambda c, tr: f'{c}|{"+".join(tr)}'


def job(a):
    c, tr, redfix = a; M.RED_FIX = redfix; assert c not in tr
    th = M.fit([M.load(x) for x in tr]); X = M.load(c); G = M.minutes(X); P, I = [], []
    for k, T in enumerate(G):
        s = M.state(X, T, th)
        if k % 10 == 0:  # physical truncation: nothing after T may change the state
            Y = M.state(M.truncate(X, T), T, th)
            for q in s: assert (s[q] == Y[q] if isinstance(s[q], str) else np.allclose(s[q], Y[q], equal_nan=True)), ('LOOK-AHEAD', c, M.hm(T), q)
        P.append(M.simulate(s, th)); I.append((s['lap'], s['stat'], [round(float(v), 3) for v in s['slope']]))
    print('done', key(c, tr), len(G), flush=True)
    return key(c, tr), dict(G=G, P=np.array(P), info=I, AC=X['AC'], th=th, lap_end={n: min((l['e'] for l in X['laps'] if l['n'] == n), default=None) for n in range(1, X['NL'] + 1)}, status=X['status'], T0=X['T0'])


def quotes_1m(c, G, AC, series=None):
    """(minutes, drivers, 2) last bid and ask of candles ending at or before each forecast minute"""
    d, pre = M.KALSHI[c]; out = np.full((len(G), len(AC), 2), np.nan); pre = pre if not series else pre.replace('KXF1RACE', series)
    for j, a in enumerate(AC):
        f = d / f'candles1m_{pre}-{a}.json'; f = f if f.exists() else f.with_name(f.stem + '_live.json')
        if not f.exists(): continue
        z = pd.DataFrame(candle_rows(M.JJ(f)), columns=['t', 'b', 'a', 'p', 'v']).drop_duplicates('t', keep='last').set_index('t')[['b', 'a']].ffill()
        if z.empty: continue
        ix = z.index.union(G); out[:, j] = z.reindex(ix).ffill().reindex(G).values
    return out


def market(c, G, AC):
    q = quotes_1m(c, G, AC); mid = q.mean(2); miss = [AC[j] for j in range(len(AC)) if np.isnan(mid[:, j]).all()]
    assert len(miss) <= 1, (c, miss); over = np.nansum(mid, 1); mid = np.where(np.isnan(mid) | (mid <= 0), .0005, mid)
    return mid / mid.sum(1, keepdims=True), over


def ll(p, w): return -np.log(np.clip(p[:, w], 1e-4, 1))


def boot(ds, rng, B=4000):
    """5-minute block bootstrap inside race; mean of race means"""
    res = np.zeros(B)
    for d in ds:
        bl = [d[i:i + 5] for i in range(0, len(d), 5)]; n = len(bl); S = np.array([b.sum() for b in bl]); L = np.array([len(b) for b in bl])
        ix = rng.integers(0, n, (B, n)); res += S[ix].sum(1) / L[ix].sum(1)
    res /= len(ds); return dict(mean=float(np.mean([d.mean() for d in ds])), lo=float(np.quantile(res, .025)), hi=float(np.quantile(res, .975)))
