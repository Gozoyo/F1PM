"""Registry of all 2023-26 races (read-only view of review/) + fetchers writing only to event_lead/."""
import sys, os, json, datetime as dt; sys.dont_write_bytecode = True
from pathlib import Path
EL = Path(__file__).resolve().parent; REV = EL.parent; V3 = REV / 'inrace_v3'; RAW = EL / 'raw'; RAW.mkdir(exist_ok=True)
sys.path.insert(0, str(REV / 'local_model'))
import net
ep = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
JJ = lambda p: json.loads(Path(p).read_text('utf8'))
iso = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
WK = JJ(V3 / 'raw/weekends_2026.json')
ORDER = list(WK)
_o = ('BEL', 'HUN', 'DUT')
DIR26 = {c: (REV / 'beat_market/raw/b' / c if c in _o else REV / 'monza_inrace/raw' if c == 'ITA' else REV / 'austin/raw/b' / c if c in ('SPA', 'AZE', 'BAH', 'SIN', 'UNIS') else V3 / 'raw/b' / c) for c in ORDER}
CAND = {c: (REV / 'beat_market/raw/b' / c / 'kalshi' if c in _o else REV / 'monza_inrace/raw/kalshi' if c == 'ITA' else REV / 'austin/raw/kalshi' / c if c in ('SPA', 'AZE', 'BAH', 'SIN', 'UNIS') else V3 / 'raw/kalshi' / c) for c in ORDER}
KEV = {c: f'KXF1RACE-{c}' + ('26' if c in ('BAH', 'SIN', 'UNIS', 'MEX', 'BRAZ', 'LASV', 'QATA') else 'GP26') for c in ORDER}


def races():
    """[dict(id, year, key, circuit, code)] in date order, races already run"""
    out = []
    for y in (2023, 2024, 2025):
        for s in JJ(V3 / f'raw/sessions_{y}.json'):
            if s['session_name'] == 'Race' and not s.get('is_cancelled'): out.append(dict(id=f'{y}_{s["circuit_short_name"]}_{s["session_key"]}', year=y, key=s['session_key'], circuit=s['circuit_short_name'], date=s['date_start'], code=None))
    for c in ORDER:
        r = WK[c]['Race']; out.append(dict(id='2026_' + c, year=2026, key=r['key'], circuit=r['circuit'], date=r['start'], code=c))
    return sorted(out, key=lambda z: z['date'])


def src(z, n):
    """path of a cached OpenF1 endpoint file for race z, or the event_lead copy"""
    mine = RAW / 'of' / str(z['key']) / f'{n}.json'
    if z['code']: c = [DIR26[z['code']] / f'{n}.json']
    else: c = [V3 / 'raw/h' / str(z['key']) / f'{n}.json', REV / 'austin/raw/h' / f'{z["year"]}_{z["circuit"]}' / f'{n}.json']
    for p in [mine] + c:
        if p.exists(): return p
    return mine


def get(z, n):
    p = src(z, n); return JJ(p) if p.exists() else None


def race_T0(z):
    """median lap-1 start; when lap 1 has no time stamp (2025 Miami) or a red flag on lap 1 moved the lap-1 stamps to the restart (2024 Suzuka, Monaco): first PIT EXIT OPEN after the scheduled start"""
    import numpy as np
    L = [l for l in get(z, 'laps') if l['date_start']]; s = [ep(l['date_start']) for l in L if l['lap_number'] == 1] or [ep(l['date_start']) - 100 for l in L if l['lap_number'] == 2]
    T0 = float(np.median(s)) if s else None; sch = ep(z['date']); rc = [(ep(r['date']), r['message'] or '') for r in get(z, 'race_control')]
    if T0 is None or any(sch <= t < T0 and m.startswith('RED FLAG') for t, m in rc): T0 = min(t for t, m in rc if t >= sch and 'PIT EXIT OPEN' in m)
    return T0
