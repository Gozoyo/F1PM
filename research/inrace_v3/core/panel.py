"""Shared minute panel for 2026 races: model input X (via mc), market quotes, labels, phase and status. Austin is locked."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from reg import *
import pickle, numpy as np, pandas as pd
import inrace_mc as M
from net import candle_rows
M.RED_FIX = True
WK = json.loads((RAW / 'weekends_2026.json').read_text())
M.NLAPS.update(NLAPS)
for c in NEW:
    M.DIR[c] = M.FPDIR[c] = RAW / 'b' / c; M.KALSHI[c] = (RAW / 'kalshi' / c, KEV[c]); M.QKEY[c] = WK[c]['Qualifying']['key']
_grid0 = M.GRID; M.GRID = lambda c: (RAW / 'a' / f'starting_grid_{M.QKEY[c]}.json') if c in NEW else _grid0(c)
CACHE = V3 / 'cache'; CACHE.mkdir(exist_ok=True)


def unlock(c):
    if c == 'UNIS' and os.environ.get('INRACE_ALLOW_AUSTIN') != '1': raise PermissionError('Austin is the final hold-out')


def loadX(c):
    """race inputs (laps, stints, pit, rc, pos, iv, grid, fp) as in inrace_mc.load"""
    unlock(c); return M.load(c)


def settle(c):
    for d in (M.KALSHI[c][0],):
        fs = sorted(d.glob('markets_*.json'))
        for f in fs:
            for m in json.loads(f.read_text('utf8'))['markets']:
                if m.get('result') == 'yes': return m['ticker'].split('-')[-1]
    import common as C
    C.quotes('KXF1RACE', c, C.T1[c]); return [a for a, v in C.results('KXF1RACE', c).items() if v == 'yes'][0]


def quotes(c, G, AC):
    d, pre = M.KALSHI[c]; out = np.full((len(G), len(AC), 2), np.nan)
    for j, a in enumerate(AC):
        f = d / f'candles1m_{pre}-{a}.json'; f = f if f.exists() else f.with_name(f.stem + '_live.json')
        if not f.exists(): continue
        z = pd.DataFrame(candle_rows(M.JJ(f)), columns=['t', 'b', 'a', 'p', 'v']).drop_duplicates('t', keep='last').set_index('t')[['b', 'a']]
        z = z[~(z.b.isna() | z.a.isna() | ((z.b <= 0) & (z.a >= .99)))]   # empty book -> carry forward
        if z.empty: continue
        out[:, j] = z.reindex(z.index.union(G)).ffill().reindex(G).values
    return out


def add_devig(mid):
    """additive de-vig (Amendment 1): common subtraction per minute, floor .0002, sums to 1"""
    m = np.where(np.isnan(mid) | (mid <= 0), .0005, mid); lo = np.full(len(m), -.5); hi = np.full(len(m), .5)
    for _ in range(60):
        x = (lo + hi) / 2; t = np.maximum(m - x[:, None], .0002).sum(1); lo = np.where(t > 1, x, lo); hi = np.where(t > 1, hi, x)
    p = np.maximum(m - hi[:, None], .0002); return p / p.sum(1, keepdims=True)


def build(c):
    X = loadX(c); G = M.minutes(X); AC = X['AC']; q = quotes(c, G, AC); mid = q.mean(2); m = np.where(np.isnan(mid) | (mid <= 0), .0005, mid)
    lap = []
    for T in G:
        lap.append(min(max([l['n'] for l in X['laps'] if l['e'] <= T], default=0), X['NL']))
    lap = np.array(lap); stat = [M.stat_at(X, T) for T in G]; fr = lap / X['NL']; win = settle(c)
    return dict(code=c, G=G, AC=AC, DN=X['DN'], NL=X['NL'], win=win, w=AC.index(win), bid=q[..., 0], ask=q[..., 1], mid=mid, pm=m / m.sum(1, keepdims=True), over=m.sum(1), pa=add_devig(mid),
                lap=lap, frac=fr, phase=np.where(fr < .25, 0, np.where(fr < .75, 1, 2)), stat=np.array(stat), neutral=np.array([s != 'GREEN' for s in stat]), T0=X['T0'])


def awrite(p, o):
    t = p.with_name(f'{p.name}.{os.getpid()}.tmp'); t.write_bytes(pickle.dumps(o)); os.replace(t, p)


def load(c):
    unlock(c); p = CACHE / f'panel_{c}.pkl'
    if not p.exists(): awrite(p, build(c))
    return pickle.loads(p.read_bytes())


def wet_share(c):
    s = M.JJ(M.DIR[c] / 'stints.json'); return sum(x['compound'] in ('INTERMEDIATE', 'WET') for x in s) / len(s)


def races():
    """evaluation list fixed by core/check.py"""
    return json.loads((V3 / 'races.json').read_text())['eval']


def market_hist(c, secs=0):
    """additively de-vigged market at G - secs (for lagged features); same rules, earlier clock"""
    P = load(c); q = quotes(c, P['G'] - secs, P['AC']); m = q.mean(2); return add_devig(m)


# inrace_mc.draws has room for 73 laps; Monaco has 78. Races up to 73 laps keep the original random numbers.
_draws0, _sim0, _big = M.draws, M.simulate, {}


def _draws_big(D, n=84):
    if D not in _big:
        g = np.random.default_rng(M.SEED); N = M.N
        _big[D] = dict(p=g.standard_normal((N, D)).astype('f4'), e=g.standard_normal((n, N, D)).astype('f4'), u=g.random((n, N)), d=g.random((n, N, D)).astype('f4'),
                       s=g.random((N, D)), st=g.random((n, N, D)).astype('f4'), sl=g.standard_normal((N, 3)).astype('f4'), r=g.standard_normal((N, D)).astype('f4'))
    return _big[D]


def _simulate(s, th):
    M.draws = _draws_big if s['NL'] > 73 else _draws0
    return _sim0(s, th)


M.simulate = _simulate
