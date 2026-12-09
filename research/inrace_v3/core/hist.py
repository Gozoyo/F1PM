"""2023-2025 races in the same X structure as inrace_mc.load (so M.state, M.stat_at, M.green_laps ... work). No Kalshi data.
list_races() -> [dict(id, year, key, circuit, ck, date, wet, ok)], loadX(id)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel import *
AU = REV / 'austin' / 'raw'; ep = M.ep; JJ = M.JJ


def _sessions():
    out = []
    for y in (2023, 2024, 2025):
        S = JJ(RAW / f'sessions_{y}.json'); q = {s['meeting_key']: s['session_key'] for s in S if s['session_name'] == 'Qualifying'}
        for s in S:
            if s['session_name'] == 'Race' and not s.get('is_cancelled'): out.append(dict(id=f'{y}_{s["circuit_short_name"]}_{s["session_key"]}', year=y, key=s['session_key'], qkey=q.get(s['meeting_key']), circuit=s['circuit_short_name'], ck=s['circuit_key'], date=s['date_start']))
    return sorted(out, key=lambda z: z['date'])


def path(z, n):
    p = RAW / 'h' / str(z['key']) / f'{n}.json'
    return p if p.exists() else AU / 'h' / f'{z["year"]}_{z["circuit"]}' / f'{n}.json'


def list_races():
    p = CACHE / 'hist_list.json'
    if p.exists(): return JJ(p)
    L = _sessions()
    for z in L:
        try:
            st = JJ(path(z, 'stints')); z['wet'] = sum(x['compound'] in ('INTERMEDIATE', 'WET') for x in st) / max(1, len(st))
            z['maxlap'] = max(l['lap_number'] for l in JJ(path(z, 'laps'))); z['ok'] = all(path(z, n).exists() for n in ('laps', 'pit', 'race_control', 'position', 'intervals', 'drivers', 'session_result'))
            z['nodry'] = sum(x['compound'] not in ('INTERMEDIATE', 'WET', 'SOFT', 'MEDIUM', 'HARD') for x in st) / max(1, len(st))
        except Exception as e: z['ok'] = False; z['err'] = repr(e)
    mx = {}
    for z in L:
        if z.get('maxlap'): mx[z['ck']] = max(mx.get(z['ck'], 0), z['maxlap'])
    for z in L: z['NL'] = mx.get(z['ck'])
    p.write_text(json.dumps(L, indent=1)); return L


def loadX(id_):
    cp = CACHE / f'hist_{id_.replace(" ", "_")}.pkl'
    if cp.exists(): return pickle.loads(cp.read_bytes())
    z = [r for r in list_races() if r['id'] == id_][0]; G = lambda n: JJ(path(z, n)); X = dict(code=id_, NL=z['NL'], meta=z)
    drv = {x['driver_number']: x['name_acronym'] for x in G('drivers')}; L = [l for l in G('laps') if l['date_start'] and l['driver_number'] in drv]
    ran = {l['driver_number'] for l in L}; drv = {k: v for k, v in drv.items() if k in ran}
    X['DN'] = sorted(drv); X['AC'] = [drv[k] for k in X['DN']]; X['IX'] = {k: i for i, k in enumerate(X['DN'])}; L = [l for l in L if l['driver_number'] in drv]
    st = {(l['driver_number'], l['lap_number']): ep(l['date_start']) for l in L}; X['laps'] = []
    X['T0'] = float(np.median([ep(l['date_start']) for l in L if l['lap_number'] == 1] or [ep(l['date_start']) - 100 for l in L if l['lap_number'] == 2]))
    for l in L:
        k = (l['driver_number'], l['lap_number']); e = st.get((k[0], k[1] + 1))
        if e is None: e = st[k] + l['lap_duration'] if l['lap_duration'] else M.NINE
        X['laps'].append(dict(d=k[0], n=k[1], s=st[k], dur=l['lap_duration'], e=e))
    X['stints'] = [dict(d=s['driver_number'], ls=s['lap_start'] or 1, c=s['compound'], a0=s['tyre_age_at_start'] or 0) for s in G('stints') if s['compound'] in M.COMPS and s['driver_number'] in drv]
    X['pit'] = []
    for p in G('pit'):
        ln = p.get('lane_duration') or p.get('pit_duration')
        if ln and p['driver_number'] in drv: X['pit'].append(dict(d=p['driver_number'], n=p['lap_number'], exit=ep(p['date']), entry=ep(p['date']) - ln, lane=ln))
    X['rc'] = [dict(t=ep(r['date']), m=(r['message'] or '').replace('VIRTUAL SAFETY CAR', 'VSC')) for r in G('race_control')]
    X['pos'] = [dict(t=ep(p['date']), d=p['driver_number'], p=p['position']) for p in G('position') if p['driver_number'] in drv]
    X['iv'] = [dict(t=ep(i['date']), d=i['driver_number'], g=i['gap_to_leader']) for i in G('intervals') if i['driver_number'] in drv]
    gp = AU / 'g' / f'starting_grid_{z["qkey"]}.json'; gr = JJ(gp) if gp.exists() else []
    X['grid'] = {x['driver_number']: (x['position'], x['lap_duration']) for x in gr}; b = [v[1] for v in X['grid'].values() if v[1]]
    if not b: b = [min(l['dur'] for l in X['laps'] if l['dur'])]   # flagged: no quali times, fastest race lap stands in
    X['qbest_from_race'] = not any(v[1] for v in X['grid'].values()); best = min(b); g = lambda k: X['grid'].get(k, (22, None))
    X['qgap'] = np.array([min(3., g(k)[1] - best) if g(k)[1] else 3. for k in X['DN']]); X['gpos'] = np.array([g(k)[0] or 22 for k in X['DN']], float); X['qbest'] = best
    X['fp'] = dict(net={}, n_stints=0, n_laps=0, src=())
    r = {x['driver_number']: x['position'] for x in G('session_result')}; w = [d for d in r if r[d] == 1]; X['win'] = w[0] if w else None; X['w'] = X['IX'].get(X['win'])
    M.prep(X); awrite(cp, X); return X


if __name__ == '__main__':
    L = list_races(); bad = 0
    for z in L:
        try:
            X = loadX(z['id']); print(z['id'], 'wet', round(z['wet'], 2), 'NL', z['NL'], 'max', z['maxlap'], 'D', len(X['DN']), 'win', X['AC'][X['w']], 'grid', len(X['grid']), 'qr', X['qbest_from_race'], 'pits', len(X['pit']), 'stat', [s for _, s in X['status'][1:]][:8], 'cheq', any(r['m'].startswith('CHEQ') for r in X['rc']))
        except Exception as e: bad += 1; print('BAD', z['id'], repr(e), z.get('err'))
    print(len(L), 'bad', bad)
