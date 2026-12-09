"""STEP 0b: minute panels for the new (out-of-sample) races: Kalshi 2025 (1-min historical candles), Kalshi 2026 wet races not in round 7
(cached in inrace_v3/raw), Polymarket 2024-26 (prices-history). Lap alignment from round 7 OpenF1 lap tables."""
from r9 import *
DATA = HERE / 'data'
LAPS = {r['meta']['code']: r for r in load_pkl(REV / 'round7' / 'cache' / 'laps.pkl')}
R7_18 = ['AUS', 'CHI', 'JAP', 'MIA', 'MON', 'BAR', 'AUT', 'BRI', 'BEL', 'HUN', 'DUT', 'ITA', 'SPA', 'AZE', 'SIN', 'MEX', 'LASV', 'QATA']


def add_devig(mid):
    """identical to inrace_v3/core/panel.add_devig"""
    m = np.where(np.isnan(mid) | (mid <= 0), .0005, mid); lo = np.full(len(m), -.5); hi = np.full(len(m), .5)
    for _ in range(60):
        x = (lo + hi) / 2; t = np.maximum(m - x[:, None], .0002).sum(1); lo = np.where(t > 1, x, lo); hi = np.where(t > 1, hi, x)
    p = np.maximum(m - hi[:, None], .0002); return p / p.sum(1, keepdims=True)


def fnum(x): return float('nan') if x in (None, '') else float(x)
def cl(c, k): z = c.get(k) or {}; return fnum(z.get('close_dollars', z.get('close')))


def candle_df(j):
    rows = sorted((c['end_period_ts'], cl(c, 'yes_bid'), cl(c, 'yes_ask')) for c in j.get('candlesticks', []))
    return rows


def T0of(r): return float(r['T0']) if np.isfinite(r['T0']) else float(r['rows'][0]['t'] - 95)


def lapgrid(code):
    r = LAPS[code]; T0 = T0of(r); fin = r['rows'][-1]['t']
    G = np.arange(np.ceil(T0 / 60) * 60, np.floor(fin / 60) * 60 + 1, 60)
    ts = np.array([x['t'] for x in r['rows']]); ns = np.array([x['n'] for x in r['rows']])
    k = np.searchsorted(ts, G, 'right') - 1; lap = np.where(k >= 0, ns[np.maximum(k, 0)], 0)
    NL = max(r['NL'], r['final']); lap = np.minimum(lap, NL)
    rows = {x['n']: x for x in r['rows']}
    stat = np.array([rows[n]['stat'] if n in rows else 'GREEN' for n in lap])
    return G, lap, NL, stat, rows, T0


def fill(rows, G):
    """last candle with end <= minute, carried forward; empty books dropped"""
    out = np.full((len(G), 2), np.nan)
    if not rows: return out
    t = np.array([x[0] for x in rows], float); b = np.array([x[1] for x in rows]); a = np.array([x[2] for x in rows])
    ok = ~(np.isnan(b) | np.isnan(a) | ((b <= 0) & (a >= .99))); t, b, a = t[ok], b[ok], a[ok]
    if not len(t): return out
    k = np.searchsorted(t, G, 'right') - 1; v = k >= 0; out[v, 0] = b[k[v]]; out[v, 1] = a[k[v]]; return out


def finish(code, src, G, lap, NL, stat, rows, T0, AC, bid, ask, mid, win, extra=None):
    w = AC.index(win)
    lead = np.array([AC.index(rows[n]['leader']) if n in rows and rows[n]['leader'] in AC else -1 for n in lap])
    d = dict(code=code, src=src, G=G, T0=T0, NL=int(NL), AC=AC, w=w, win=win, bid=bid, ask=ask, mid=mid, pa=add_devig(mid), lap=lap, frac=lap / NL, stat=stat,
             leader=lead, lap_rows=rows, wet=float(LAPS[code]['meta']['wet'] or 0), year=int(LAPS[code]['meta']['year']) if LAPS[code]['meta'].get('year') else 2026,
             lap_winner=LAPS[code]['winner'])
    if extra: d.update(extra)
    return d


def kalshi25():
    MAP = json.loads((REV / 'round4' / 'pole' / 'cache' / 'k25_mapping.json').read_text(encoding='utf8')); out = {}
    for ev, m in MAP.items():
        if not ev.startswith('KXF1RACE-'): continue
        code = m['code']; G, lap, NL, stat, rows, T0 = lapgrid(code)
        mk = json.loads((REV / 'round4' / 'pole' / 'cache' / 'k25' / f'markets_historical_{ev}_p0.json').read_text(encoding='utf8'))['markets']
        AC = []; Q = []; win = None
        for x in mk:
            t = x['ticker']; a = t.split('-')[-1]; f = DATA / 'k25' / f'c1_{t}.json'
            if not f.exists(): continue
            AC.append(a); Q.append(fill(candle_df(json.loads(f.read_text(encoding='utf8'))), G))
            if x.get('result') == 'yes': win = a
        if win is None or not AC: print('skip', ev); continue
        Q = np.stack(Q, 1); bid, ask = Q[..., 0], Q[..., 1]; mid = Q.mean(2)
        out[code] = finish(code, 'K25', G, lap, NL, stat, rows, T0, AC, bid, ask, mid, win, dict(event=ev))
    return out


def kalshi26_wet():
    out = {}
    for c in ('CAN', 'BRAZ', 'BAH'):
        d = REV / 'inrace_v3' / 'raw' / 'kalshi' / c; d9 = DATA / 'k26' / c
        files = sorted(d.glob('candles1m_*.json')) if d.exists() else []
        files = files + (sorted(d9.glob('candles1m_*.json')) if d9.exists() else [])
        if not files: print('no 1m data', c); continue
        G, lap, NL, stat, rows, T0 = lapgrid(c); AC = []; Q = []
        for f in files:
            a = f.stem.replace('_live', '').split('-')[-1]
            if a in AC: continue
            AC.append(a); Q.append(fill(candle_df(json.loads(f.read_text(encoding='utf8'))), G))
        win = LAPS[c]['winner']
        if win not in AC: print('winner not in contracts', c); continue
        Q = np.stack(Q, 1); out[c] = finish(c, 'K26wet', G, lap, NL, stat, rows, T0, AC, Q[..., 0], Q[..., 1], Q.mean(2), win)
    return out


def poly():
    f = DATA / 'pm_report.json'
    if not f.exists(): return {}, {}
    rep = json.loads(f.read_text(encoding='utf8')); out = {}; pre = {}
    for slug, e in rep.items():
        import re, datetime as _dt
        mm = re.search(r'(\d{4}-\d{2}-\d{2})$', slug)
        if mm and abs(_dt.datetime.fromisoformat(mm.group(1) + 'T12:00:00+00:00').timestamp() - e['T0']) > 1.5 * 86400:
            print('PM slug date does not match race, skipped:', slug, e['code']); continue
        code = e['code']; G, lap, NL, stat, rows, T0 = lapgrid(code); AC = []; P = []; P1 = []; win = None
        for m in e['markets']:
            ac = m['ac'] if m['ac'] != 'OTHER' else f'OTHER{len(AC)}'
            if ac in AC: ac = ac + '_2'
            fr = DATA / 'pm' / f'ph_{slug}_{m["token"][-12:]}_{int(e["T0"]) - 1800}.json'
            h = json.loads(fr.read_text(encoding='utf8'))['history'] if fr.exists() else []
            t = np.array([z['t'] for z in h], float); p = np.array([z['p'] for z in h], float); v = np.full(len(G), np.nan)
            if len(t):
                o = np.argsort(t); t, p = t[o], p[o]; k = np.searchsorted(t, G, 'right') - 1; ok = k >= 0; v[ok] = p[k[ok]]
            AC.append(ac); P.append(v)
            try:
                op = json.loads(m['outcomePrices'])
                if float(op[0]) > .5: win = ac
            except Exception: pass
            if e.get('T1'):
                f1 = DATA / 'pm' / f'ph_{slug}_{m["token"][-12:]}_{int(e["T1"]) - 7200}.json'
                h1 = json.loads(f1.read_text(encoding='utf8'))['history'] if f1.exists() else []
                h1 = [z for z in h1 if z['t'] <= e['T1']]
                P1.append(max(h1, key=lambda z: z['t'])['p'] if h1 else np.nan)
        P = np.stack(P, 1)
        if win is None: print('PM no winner', slug); continue
        if np.isfinite(P).any(0).sum() >= 3:
            out[code] = finish(code, 'PM', G, lap, NL, stat, rows, T0, AC, P, P, P, win, dict(slug=slug))
        if e.get('T1') and np.isfinite(P1).sum() >= 3:
            p1 = np.array(P1, float); pre[code] = dict(AC=AC, p=p1, pa=add_devig(p1[None])[0], win=win, slug=slug, n_finite=int(np.isfinite(p1).sum()))
    return out, pre


def coverage(d, top=6):
    """share of race minutes with a quote for each of the top-6 contracts at the first minute"""
    j = np.argsort(-np.nan_to_num(d['mid'][0], nan=0))[:top]; return float(np.isfinite(d['mid'][:, j]).mean())


def main():
    K = kalshi25(); K2 = kalshi26_wet(); PM, PRE = poly()
    allp = {}; info = {}
    for src in (K, K2):
        for c, d in src.items():
            d['cov'] = coverage(d); allp['K|' + c] = d
    for c, d in PM.items(): d['cov'] = coverage(d); allp['P|' + c] = d
    for k in [k for k, d in allp.items() if min(d['lap_rows']) > 1]:
        print('EXCLUDED (lap table incomplete, starts at lap %d):' % min(allp[k]['lap_rows']), k); info[k] = dict(excluded='lap table starts at lap %d' % min(allp[k]['lap_rows'])); del allp[k]
    for k, d in allp.items():
        info[k] = dict(src=d['src'], minutes=len(d['G']), NL=d['NL'], n_contracts=len(d['AC']), cov=d['cov'], wet=d['wet'], win=d['win'], lap_winner=d['lap_winner'],
                       win_match=d['win'] == d['lap_winner'], max_lap=int(d['lap'].max()), in_r7=d['code'] in R7_18)
    sets = dict(K25_dry=[k for k, d in allp.items() if d['src'] == 'K25' and d['wet'] <= .05 and d['cov'] >= .8],
                K_all=[k for k, d in allp.items() if d['src'] in ('K25', 'K26wet') and d['cov'] >= .8],
                PM_new=[k for k, d in allp.items() if d['src'] == 'PM' and d['code'] not in R7_18 and d['cov'] >= .8 and d['code'] != 'UNIS'],
                PM_all=[k for k, d in allp.items() if d['src'] == 'PM' and d['cov'] >= .8])
    (CACHE / 'panels.pkl').write_bytes(pickle.dumps(dict(P=allp, pre_pm=PRE, sets=sets)))
    jdump(dict(info=info, sets=sets, pre_pm={c: dict(slug=v['slug'], n_finite=v['n_finite']) for c, v in PRE.items()}), HERE / 'data_report.json')
    for k, v in info.items(): print(k, v)
    print({k: len(v) for k, v in sets.items()})


if __name__ == '__main__': main()
