"""Round 4 pole: shared loaders. Read-only use of round2 form code/caches, kalshi CSV and the 2025 pull in ./cache."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys; sys.dont_write_bytecode = True
from pathlib import Path
P = Path(__file__).resolve().parent; REV = P.parents[1]; R2F = REV / 'round2' / 'form'
if str(R2F) not in sys.path: sys.path.insert(0, str(R2F))
import numpy as np, pandas as pd, json, glob, pickle
import data as DT
SEED = 598; B = 10000; FEE = .07
KEV26 = {c: c + ('26' if c in ('BAH', 'SIN', 'UNIS', 'MEX', 'BRAZ', 'LASV', 'QATA') else 'GP26') for c in DT.jl(DT.RAW / 'weekends_2026.json')}


def fee(c): return FEE * c * (1 - c)


def boot(x, seed=SEED, q=(.025, .975)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 2: return dict(mean=float(x.mean()) if n else None, lo=None, hi=None, lo90=None, hi90=None, n=n, se=None)
    m = x[np.random.default_rng(seed).integers(0, n, (B, n))].mean(1)
    return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / n ** .5), lo=float(np.quantile(m, q[0])), hi=float(np.quantile(m, q[1])),
                lo90=float(np.quantile(m, .05)), hi90=float(np.quantile(m, .95)), n=n, npos=int((x > 0).sum()), nneg=int((x < 0).sum()))


def add_devig(m):
    lo, hi = -.5, .5
    for _ in range(60):
        x = (lo + hi) / 2
        if np.maximum(m - x, .0002).sum() > 1: lo = x
        else: hi = x
    p = np.maximum(m - hi, .0002); return p / p.sum()


def _k26():
    k = pd.read_csv(REV / 'kalshi' / 'kalshi_f1_2026_candles.csv'); k['ts'] = pd.to_datetime(k.candle_end_ts_utc).astype('int64') // 10 ** 9
    return k.rename(columns={'yes_bid_close': 'bid', 'yes_ask_close': 'ask', 'market_result': 'result'})[['series_ticker', 'event_ticker', 'market_ticker', 'result', 'ts', 'bid', 'ask']]


def _f(x): return np.nan if x in (None, '') else float(x)


def _k25():
    rows = []; mp = json.loads((P / 'cache' / 'k25_mapping.json').read_text('utf8')) if (P / 'cache' / 'k25_mapping.json').exists() else {}
    res = {}
    for f in glob.glob(str(P / 'cache' / 'k25' / 'markets_*.json')):
        for m in json.loads(Path(f).read_text('utf8')).get('markets', []): res[m['ticker']] = m.get('result')
    for f in glob.glob(str(P / 'cache' / 'k25' / 'candles60_*.json')):
        tk = Path(f).stem.replace('candles60_', '').replace('_live', ''); ev = tk.rsplit('-', 1)[0]
        if ev not in mp: continue
        for c in json.loads(Path(f).read_text('utf8')).get('candlesticks', []):
            rows.append((tk.split('-')[0], ev, tk, res.get(tk), c['end_period_ts'], _f((c.get('yes_bid') or {}).get('close_dollars', (c.get('yes_bid') or {}).get('close'))), _f((c.get('yes_ask') or {}).get('close_dollars', (c.get('yes_ask') or {}).get('close')))))
    return pd.DataFrame(rows, columns=['series_ticker', 'event_ticker', 'market_ticker', 'result', 'ts', 'bid', 'ask']), mp


def load_all():
    """-> W, K (all candles), EV {code: {'KXF1RACE': event, 'KXF1RACEPODIUM': event}}"""
    W, _ = DT.load(); k26 = _k26(); k25, mp = _k25(); K = pd.concat([k26, k25], ignore_index=True).sort_values(['market_ticker', 'ts'])
    EV = {}
    for c, e in KEV26.items():
        for s in ('KXF1RACE', 'KXF1RACEPODIUM'): EV.setdefault(c, {})[s] = f'{s}-{e}'
    for e, v in mp.items(): EV.setdefault(v['code'], {})[e.split('-')[0]] = e
    return W, K, EV


class Quotes:
    def __init__(self, K): self.g = {e: z for e, z in K.groupby('event_ticker')}

    def at(self, ev, t):
        """{acronym: (bid, ask, result, ts of quote)} using the last candle ending <= t per market (forward-filled)."""
        z = self.g.get(ev)
        if z is None: return None
        o = {}
        for tk, h in z.groupby('market_ticker'):
            h = h.sort_values('ts'); h = h.assign(bid=h.bid.ffill(), ask=h.ask.ffill()); h = h[h.ts <= t]
            a = tk.rsplit('-', 1)[1]
            o[a] = (float(h.bid.iloc[-1]), float(h.ask.iloc[-1]), z[z.market_ticker == tk].result.iloc[0], int(h.ts.iloc[-1])) if len(h) else (np.nan, np.nan, z[z.market_ticker == tk].result.iloc[0], None)
        return o


def quali_order(w):
    """acronyms in quali classification order (non-classified at the end by gap)"""
    q = w['q']; return sorted(q, key=lambda a: (q[a][0] if q[a][0] else 99, q[a][1] if np.isfinite(q[a][1]) else 99))


def gap12(w):
    o = quali_order(w); g = [w['q'][a][1] for a in o[:2]]
    return float(g[1] - (g[0] if np.isfinite(g[0]) else 0.)) if np.isfinite(g[1]) else np.nan


def winner(w): return [a for a, p in w['res'].items() if p == 1][0]
def top3(w): return [a for a, p in w['res'].items() if p in (1, 2, 3)]


def jdump(p, o): Path(p).write_text(json.dumps(o, indent=1, ensure_ascii=False, default=lambda z: z.tolist() if hasattr(z, 'tolist') else float(z) if isinstance(z, (np.floating, np.integer)) else str(z)), 'utf8')
