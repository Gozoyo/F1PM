"""Round 10 data: leader lap rows for every race with lap data (2023-2026), enriched with tyre compounds, track descriptors
(earlier seasons only, shrunk) and the pre-race DF4 strength gap; plus the minute panels with Kalshi quotes
(2026: 18 dry races from round 8; 2025: 20 dry races from round 9). Everything read-only from earlier rounds."""
from r10 import *
import glob
LAPS = load_pkl(REV / 'round7' / 'cache' / 'laps.pkl')
PR = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); DPR = PR['D']; DF4 = PR['PR']['DF4']
IDXC = {d['code']: i for i, d in enumerate(DPR)}
for _r in LAPS: _r['ord'] = IDXC[_r['meta']['code']]
LAPS.sort(key=lambda r: r['ord'])
R18 = ['AUS', 'CHI', 'JAP', 'MIA', 'MON', 'BAR', 'AUT', 'BRI', 'BEL', 'HUN', 'DUT', 'ITA', 'SPA', 'AZE', 'SIN', 'MEX', 'LASV', 'QATA']
CR = {'SOFT': 0, 'MEDIUM': 1, 'HARD': 2, 'INTERMEDIATE': 3, 'WET': 4}


# ------------------------------------------------------------ compounds
def stints_for(code, year):
    """[(driver acronym, lap_start, compound)] from cached OpenF1 stints"""
    if year < 2026:
        f = [p for p in (REV / 'inrace_v3' / 'cache').glob('hist_*.pkl') if p.stem.startswith('hist_' + code.replace(' ', '_') + '_')]
        if not f: return None
        X = load_pkl(f[0]); ac = dict(zip(X['DN'], X['AC']))
        return [(ac.get(s['d']), s['ls'], s['c']) for s in X['stints'] if s['d'] in ac]
    for root in ('inrace_v3', 'beat_market', 'austin', 'monza_inrace', 'event_lead', 'local_model'):
        d = REV / root / 'raw' / 'b' / code
        if (d / 'stints.json').exists() and (d / 'drivers.json').exists():
            ac = {x['driver_number']: x['name_acronym'] for x in json.loads((d / 'drivers.json').read_text(encoding='utf8'))}
            return [(ac.get(s['driver_number']), s['lap_start'] or 1, s['compound']) for s in json.loads((d / 'stints.json').read_text(encoding='utf8')) if s['driver_number'] in ac]
    return None


def comp_at(st, a, n):
    s = [x for x in st if x[0] == a and x[1] <= n]
    if not s: return None
    return max(s, key=lambda x: x[1])[2]


# ------------------------------------------------------------ track descriptors (copy of round7/desc.py logic)
def _race_stats():
    out = []
    for r in LAPS:
        s = r['stats']; m = r['meta']
        if (m['wet'] or 0) > .05 or (s['passes'] == 0 and s['n_pit'] == 0) or m['code'] == 'UNIS': continue
        out.append(dict(code=m['code'], circuit=m['circuit'], year=m['year'], laps=r['final'], OD=float(s['passes']), pit_loss=s['pit_loss'] if s['n_pit'] >= 5 else None,
                        scvsc=s['scvsc_per_lap']))
    return out


RS = _race_stats()


def track(circuit, year, k=1.):
    """z-scores of shrunk circuit values from earlier seasons only (0 = global mean / no history)"""
    E = [z for z in RS if z['year'] < year]; o = {}
    for n in ('OD', 'pit_loss', 'scvsc'):
        g = [z[n] for z in E if z[n] is not None]; c = [z[n] for z in E if z[n] is not None and z['circuit'] == circuit]
        if not g: o[n] = 0.; continue
        mu, sd = float(np.mean(g)), float(np.std(g)) or 1.; shr = (len(c) * (float(np.mean(c)) if c else 0) + k * mu) / (len(c) + k); o[n] = (shr - mu) / sd
    o['street'] = float(circuit in STREET); return o


# ------------------------------------------------------------ build
def build():
    out = {}; miss = []
    for r in LAPS:
        m = r['meta']; code = m['code']; yr = m['year'] or 2026
        if code == 'UNIS': continue
        st = stints_for(code if yr == 2026 else f'{yr}_{m["circuit"]}', yr)
        if st is None: miss.append(code)
        i = r['ord']; pre = DF4.get(i) if isinstance(DF4, dict) else None
        pdf = dict(zip(DPR[i]['ac'], np.asarray(pre, float))) if pre is not None else None
        tk = track(m['circuit'], yr)
        rows = []
        for row in r['rows']:
            x = dict(row)
            cL = comp_at(st, row['leader'], row['n']) if st else None; c2 = comp_at(st, row['p2'], row['n']) if st else None
            x['cL'] = CR.get(cL, 1); x['c2'] = CR.get(c2, 1); x['comp_known'] = int(cL is not None and c2 is not None)
            x['str'] = float(np.log(max(pdf.get(row['leader'], 1e-3), 1e-3)) - np.log(max(pdf.get(row['p2'], 1e-3), 1e-3))) if pdf else 0.
            rows.append(x)
        out[code] = dict(code=code, year=yr, circuit=m['circuit'], wet=float(m['wet'] or 0), NL=int(max(r['NL'], r['final'])), final=int(r['final']), winner=r['winner'],
                         rows=rows, track=tk, has_df4=pdf is not None, start1=min(x['n'] for x in r['rows']) <= 1, T0=r['T0'])
    return out, miss


def panels():
    """minute panels: 2026 (round8 cache) + 2025 dry (round9 panels)"""
    D = load_pkl(REV / 'round8' / 'cache' / 'inrace.pkl'); LP = {r['meta']['code']: r for r in LAPS}; P = {}
    for c in R18:
        d = D[c]; r = LP[c]; rows = {x['n']: x for x in r['rows']}; d['lap_rows'] = rows; d['T0'] = float(r['T0'])
        d['leader'] = np.array([d['AC'].index(rows[n]['leader']) if n in rows and rows[n]['leader'] in d['AC'] else -1 for n in d['lap']]); d['src'] = 'K26'; d['year'] = 2026
        P[c] = d
    P9 = load_pkl(REV / 'round9' / 'cache' / 'panels.pkl')
    K25 = P9['sets']['K25_dry']
    for k in K25:
        d = P9['P'][k]; d['year'] = 2025; P[d['code']] = d
    return P, R18, [P9['P'][k]['code'] for k in K25]


if __name__ == '__main__':
    L, miss = build(); P, S26, S25 = panels()
    (CACHE / 'data10.pkl').write_bytes(pickle.dumps(dict(L=L, P=P, S26=S26, S25=S25)))
    print('races', len(L), 'no stints:', miss)
    print('dry with lap1', sum(1 for v in L.values() if v['wet'] <= .05 and v['start1']), 'df4 available', sum(v['has_df4'] for v in L.values()))
    print('comp known share', np.mean([x['comp_known'] for v in L.values() for x in v['rows']]))
    print('panels', len(P), len(S26), len(S25)); print('2025 test codes', S25)
    print('example track', {c: L[c]['track'] for c in ('MON', 'ITA', 'LASV') if c in L})
