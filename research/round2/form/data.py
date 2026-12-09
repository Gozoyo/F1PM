"""Raw weekend table 2023-26 (no features). Every block has known_at. Cached in form/cache/weekends.pkl."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys; sys.dont_write_bytecode = True
from pathlib import Path
F = Path(__file__).resolve().parent; R2 = F.parent; REV = R2.parent; CACHE = F / 'cache'; CACHE.mkdir(exist_ok=True)
import json, pickle, datetime as dt, numpy as np
V3 = REV / 'inrace_v3'; AU = REV / 'austin' / 'raw'; BM = REV / 'beat_market' / 'raw'; RAW = V3 / 'raw'
jl = lambda p: json.loads(Path(p).read_text('utf8')); ep = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


def first(*ps):
    for p in ps:
        if Path(p).exists(): return jl(p)
    return None


LINE = {'AlphaTauri': 'RB', 'Racing Bulls': 'RB', 'Alfa Romeo': 'SAU', 'Kick Sauber': 'SAU', 'Audi': 'SAU'}   # same entry under a new name
DRY = ['SOFT', 'MEDIUM', 'HARD']


def ridge_fe(rows, cols):
    """rows [(driver, comp, age, lap, dur)] -> {driver: (effect centred on the field median in %, n)}; dur ~ driver + compound offset + compound x age (+ lap). small ridge, one robust refit"""
    if len(rows) < 30: return {}
    ds = sorted({r[0] for r in rows}); D = len(ds); ix = {d: i for i, d in enumerate(ds)}; A = np.zeros((len(rows), D + 6)); y = np.array([r[4] for r in rows]); base = np.median(y); y = y - base
    for k, (d, c, a, n, v) in enumerate(rows):
        A[k, ix[d]] = 1
        if c != 1: A[k, D + (0 if c == 0 else 1)] = 1
        A[k, D + 2 + c] = a
        if 'lap' in cols: A[k, D + 5] = n
    pen = np.r_[np.full(D, 1e-4), [.3, .3], np.full(3, 3.), 3.]; keep = np.ones(len(y), bool)
    for _ in range(2):
        b = np.linalg.solve(A[keep].T @ A[keep] + np.diag(pen), A[keep].T @ y[keep]); rs = y - A @ b; s = 1.4826 * np.median(abs(rs)) + .15; keep = abs(rs) < 3 * s
    n = np.bincount([ix[r[0]] for r, k in zip(rows, keep) if k], minlength=D)
    if not (n >= 3).any(): return {}
    med = np.median(b[:D][n >= 3]); return {d: (float(100 * (b[i] - med) / base), int(n[i])) for d, i in ix.items() if n[i] >= 3}


def stint_lookup(st):
    o = {}
    for s in st or []: o.setdefault(s['driver_number'], []).append(s)
    for v in o.values(): v.sort(key=lambda s: s['lap_start'] or 1)

    def f(d, n):
        z = [s for s in o.get(d, []) if (s['lap_start'] or 1) <= n]
        return z[-1] if z else None
    return f


def race_pace(laps, st):
    """clean dry racing laps -> % pace effect per driver"""
    f = stint_lookup(st); out = {l['driver_number']: set() for l in laps}
    for l in laps:
        if l.get('is_pit_out_lap'): out[l['driver_number']] |= {l['lap_number'], l['lap_number'] - 1}
    L = [l for l in laps if l['lap_duration'] and l['lap_number'] > 1 and l['lap_number'] not in out[l['driver_number']]]
    if len(L) < 100: return {}
    q = np.quantile([l['lap_duration'] for l in L], .25); L = [l for l in L if l['lap_duration'] < q * 1.06]; by = {}
    for l in L: by.setdefault(l['driver_number'], []).append(l['lap_duration'])
    md = {d: np.median(v) for d, v in by.items()}; rows = []
    for l in L:
        d = l['driver_number']; s = f(d, l['lap_number'])
        if l['lap_duration'] > md[d] + 2.5 or s is None or s['compound'] not in DRY: continue
        rows.append((d, DRY.index(s['compound']), (s['tyre_age_at_start'] or 0) + l['lap_number'] - (s['lap_start'] or 1), l['lap_number'], l['lap_duration']))
    return ridge_fe(rows, ('lap',))


def long_run(parts):
    """practice (and sprint) stints with >= 5 clean consecutive laps -> % pace effect per driver"""
    rows = []
    for laps, st in parts:
        if not laps or not st: continue
        lp = {}
        for l in laps:
            if l['lap_duration'] and not l['is_pit_out_lap']: lp.setdefault(l['driver_number'], {})[l['lap_number']] = l['lap_duration']
        for x in st:
            if x['compound'] not in DRY or not x['lap_start'] or not x['lap_end'] or x['lap_end'] - x['lap_start'] + 1 < 6: continue
            z = [(n, lp.get(x['driver_number'], {}).get(n)) for n in range(x['lap_start'] + 1, x['lap_end'])]; z = [(n, v) for n, v in z if v]
            if len(z) < 5: continue
            md = np.median([v for _, v in z]); z = [(n, v) for n, v in z if abs(v / md - 1) < .02]
            if len(z) < 5: continue
            rows += [(x['driver_number'], DRY.index(x['compound']), (x['tyre_age_at_start'] or 0) + n - x['lap_start'], n, v) for n, v in z]
    if rows:
        q = np.quantile([r[4] for r in rows], .25); rows = [r for r in rows if r[4] < q * 1.05]
    return ridge_fe(rows, ())


def quali(qr):
    """{driver: (position or None, last-segment gap or nan, best lap or nan)}"""
    o = {}
    for x in qr:
        g = x.get('gap_to_leader') or []; g = g if isinstance(g, list) else [g]; g = [v for v in g if isinstance(v, (int, float))]
        t = x.get('duration') or []; t = t if isinstance(t, list) else [t]; t = [v for v in t if isinstance(v, (int, float))]
        o[x['driver_number']] = (x['position'] if isinstance(x['position'], int) else None, g[-1] if g else np.nan, min(t) if t else np.nan)
    return o


def fp_2026(c):
    for b in (RAW / 'b' / c, AU / 'b' / c, BM / 'b' / c):
        if (b / 'FP2_laps.json').exists(): return 'FP2', [(jl(b / 'FP2_laps.json'), jl(b / 'FP2_stints.json'))]
        if (b / 'FP1_laps.json').exists(): return 'FP1+SPRINT', [(jl(b / f'{n}_laps.json'), jl(b / f'{n}_stints.json')) for n in ('FP1', 'SPRINT') if (b / f'{n}_laps.json').exists()]
    return None, []


def build():
    out = []; miss = []
    for y in (2023, 2024, 2025, 2026):
        S = jl(RAW / f'sessions_{y}.json'); mk = {}
        for s in S:
            if not s.get('is_cancelled'): mk.setdefault(s['meeting_key'], {})[s['session_name']] = s
        wk26 = {v['Race']['key']: c for c, v in jl(RAW / 'weekends_2026.json').items()} if y == 2026 else {}
        for m, ss in mk.items():
            if 'Race' not in ss or 'Qualifying' not in ss: continue
            q, r = ss['Qualifying'], ss['Race']; qk, rk = q['session_key'], r['session_key']
            if y == 2026:
                if rk not in wk26: continue
                c = wk26[rk]; D = next((b for b in (RAW / 'b' / c, AU / 'b' / c, BM / 'b' / c) if (b / 'session_result.json').exists()), None)
                if c == 'ITA': D = REV / 'monza_inrace' / 'raw'
                if D is None: miss.append((c, 'race')); continue
                A = [RAW / 'a', AU / 'a', BM / 'a']; qr = first(*[a / f'session_result_{qk}.json' for a in A]); qd = first(*[a / f'drivers_{qk}.json' for a in A])
                rr = jl(D / 'session_result.json'); rd = jl(D / 'drivers.json'); laps, st = jl(D / 'laps.json'), jl(D / 'stints.json')
                fp, parts = fp_2026(c); sg = first(*[a / f'starting_grid_{qk}.json' for a in A], REV / 'monza_inrace' / 'raw' / f'starting_grid_q{qk}.json'); code = c
            else:
                H = RAW / 'h' / str(rk); H = H if (H / 'laps.json').exists() else AU / 'h' / f'{y}_{r["circuit_short_name"]}'
                qr, qd = first(R2 / 'raw' / 'q' / f'session_result_{qk}.json'), first(R2 / 'raw' / 'q' / f'drivers_{qk}.json')
                rr = first(H / 'session_result.json', AU / 'g' / f'session_result_{rk}.json'); rd = first(H / 'drivers.json'); laps, st = first(H / 'laps.json'), first(H / 'stints.json')
                P = []
                for nm in ('Practice 1', 'Practice 2', 'Sprint'):
                    if nm not in ss: continue
                    k = ss[nm]['session_key']; L, T = first(R2 / 'raw' / 'p' / f'laps_{k}.json'), first(R2 / 'raw' / 'p' / f'stints_{k}.json')
                    if L and T: P.append((nm, L, T))
                if any(p[0] == 'Practice 2' for p in P): P = [p for p in P if p[0] == 'Practice 2']
                parts = [(L, T) for _, L, T in P]; fp = '+'.join(p[0] for p in P) or None; sg = first(AU / 'g' / f'starting_grid_{qk}.json'); code = f'{y}_{r["circuit_short_name"]}'
            if not qr or not rr or not qd or not rd or not any(x['position'] == 1 for x in rr): miss.append((code, 'qr' if not qr else 'rr/drivers')); continue
            T1 = ep(q['date_end']) + 3600; assert ep(q['date_end']) < T1 < ep(r['date_start']), code
            for nm in (fp or '').replace('FP1', 'Practice 1').replace('FP2', 'Practice 2').replace('SPRINT', 'Sprint').split('+'):
                if nm: assert ep(ss[nm]['date_end']) <= T1, (code, nm)
            team = lambda dd: {x['driver_number']: LINE.get(x['team_name'], x['team_name']) for x in dd}
            wet = np.mean([x['compound'] in ('INTERMEDIATE', 'WET') for x in st]) if st else np.nan
            Q = quali(qr); rp = race_pace(laps, st) if laps and st and wet <= .05 else {}
            ids = {x['driver_number']: x['name_acronym'] for x in list(rd) + list(qd)}; assert len(set(ids.values())) == len(ids), code   # car numbers change between seasons (champion's 1): link a car to its own past by a stable id, used for linking only
            K = lambda m: {ids[d]: v for d, v in m.items() if d in ids}
            out.append(dict(code=code, year=y, circuit=r['circuit_short_name'], ck=r['circuit_key'], T1=T1, rstart=ep(r['date_start']), rknown=ep(r['date_end']), qknown=ep(q['date_end']), sprint='Sprint' in ss, q=K(Q), qteam=K(team(qd)), qac={x['name_acronym']: x['name_acronym'] for x in qd},
                            res=K({x['driver_number']: x['position'] for x in rr}), rteam=K(team(rd)), grid=K({x['driver_number']: x['position'] for x in sg}) if sg else {}, wet=float(wet), rp=K(rp), lr=K(long_run(parts)), fp=fp, qbest=float(np.nanmin([v[2] for v in Q.values()]))))
    out.sort(key=lambda z: z['rstart'])
    for a, b in zip(out, out[1:]): assert a['rknown'] < b['T1'], (a['code'], b['code'])
    return out, miss


def load():
    p = CACHE / 'weekends.pkl'
    if not p.exists(): p.write_bytes(pickle.dumps(build()))
    return pickle.loads(p.read_bytes())


if __name__ == '__main__':
    W, miss = load(); print(len(W), 'missing', miss)
    for w in W:
        sp = [d for d in w['res'] if w['res'][d] == 1][0]
        print(w['code'], dt.datetime.fromtimestamp(w['T1'], dt.timezone.utc).strftime('%m-%d %H:%M'), 'q', len(w['q']), 'rp', len(w['rp']), 'lr', len(w['lr']), w['fp'], 'wet %.2f' % w['wet'], 'grid', len(w['grid']), 'win qpos', w['q'].get(sp, (None,))[0], 'spr', w['sprint'])
