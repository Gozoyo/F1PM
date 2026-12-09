"""Per-race signals and events -> cache/sig_<key>.pkl"""
import pickle, numpy as np
from reg2 import *
SIGS = ['a1_yellow', 'a2_dbl_yellow', 'a3_stopped', 'a4_incident', 'a5_debris_rec', 'a6_rain_grip', 'b_slow_car', 'c1_iv_silent', 'c2_lap_overdue', 'd1_rain_on', 'd2_radio']
LEADSET = ['a1_yellow', 'a2_dbl_yellow', 'a3_stopped', 'a5_debris_rec', 'b_slow_car', 'c2_lap_overdue']
CA = EL / 'cache'; CA.mkdir(exist_ok=True)


def merge(t, gap=60.):
    """alarms within gap s of the previous raw alarm are one alarm (first time kept)"""
    o = []; last = -1e18
    for x in sorted(t):
        if x - last > gap: o.append(x)
        last = x
    return np.array(o)


def status(rc, laps, best):
    out = [(0., 'GREEN')]; s = 'GREEN'; red0 = None; sst = False
    ev = [(r['t'], 0, r['m']) for r in rc] + [(l['e'], 1, l['e'] - l['s']) for l in laps]
    for t, k, m in sorted(ev, key=lambda z: (z[0], z[1])):
        o = s
        if k == 0:
            if m.startswith('RED FLAG'): s = 'RED'; red0 = t; sst = False
            elif s == 'RED':
                if m.startswith(('STANDING START', 'ROLLING START')): sst = True
                if m == 'PIT EXIT OPEN' and t > red0 + 60 and sst: s = 'GREEN'
            elif m == 'SAFETY CAR DEPLOYED': s = 'SC'
            elif m in ('VSC DEPLOYED', 'VIRTUAL SAFETY CAR DEPLOYED'): s = 'VSC'
            elif m == 'TRACK CLEAR': s = 'GREEN'
        elif s == 'RED' and m < 2 * best and t > red0 + 600: s = 'GREEN'
        if s != o: out.append((t, s))
    return out


def build(z):
    f = CA / f'sig_{z["key"]}.pkl'
    if f.exists(): return pickle.loads(f.read_bytes())
    rc = sorted([dict(t=ep(r['date']), m=(r['message'] or '').strip(), flag=r['flag'], car=r['driver_number']) for r in get(z, 'race_control')], key=lambda r: r['t'])
    L0 = [l for l in get(z, 'laps') if l['date_start']]; st = {(l['driver_number'], l['lap_number']): ep(l['date_start']) for l in L0}
    T0 = race_T0(z)
    ch = [r['t'] for r in rc if r['m'].startswith('CHEQUERED')]; laps = []
    for l in L0:
        k = (l['driver_number'], l['lap_number']); e = st.get((k[0], k[1] + 1)) or (st[k] + l['lap_duration'] if l['lap_duration'] else None)
        laps.append(dict(d=k[0], n=k[1], s=st[k], e=e, dur=l['lap_duration']))
    best = min(l['dur'] for l in laps if l['dur']); T1 = ch[0] if ch else max(l['s'] for l in laps)
    track = status(rc, [l for l in laps if l['e']], best); ev = []
    for i in range(1, len(track)):
        t, s = track[i]; p = track[i - 1][1]
        if s != 'GREEN' and T0 < t < T1:
            ev.append(dict(t=t, s=s, prev=p, lastg=max(track[i - 1][0], T0) if p == 'GREEN' else None, race=z['id'], year=z['year'], key=z['key'], code=z['code'], end=track[i + 1][0] if i + 1 < len(track) else T1))
    S = {k: [] for k in SIGS}
    for r in rc:
        if not T0 <= r['t'] <= T1: continue
        m = r['m']
        if r['flag'] == 'YELLOW': S['a1_yellow'].append(r['t'])
        if r['flag'] == 'DOUBLE YELLOW': S['a2_dbl_yellow'].append(r['t'])
        if 'STOPPED' in m: S['a3_stopped'].append(r['t'])
        if 'INCIDENT' in m and ('NOTED' in m or 'INVESTIGAT' in m) and not any(w in m for w in ('TRACK LIMIT', 'PIT ', 'SPEEDING', 'FALSE START', 'STARTING PROC', 'NO FURTHER', 'SAFETY CAR', 'VSC', 'RED FLAG')): S['a4_incident'].append(r['t'])
        if any(w in m for w in ('DEBRIS', 'RECOVERY VEHICLE', 'MARSHALS ON TRACK', 'OFF TRACK AND')): S['a5_debris_rec'].append(r['t'])
        if any(w in m for w in ('RISK OF RAIN', 'SLIPPERY', 'LOW GRIP', 'RAIN')): S['a6_rain_grip'].append(r['t'])
    pit = []; pj = get(z, 'pit'); haspit = bool(pj)
    for p in pj or []:
        ln = p.get('lane_duration') or p.get('pit_duration'); x = ep(p['date']); pit.append((p['driver_number'], p['lap_number'], x - (ln or 40), x))
    inpit = lambda d, a, b: any(q[0] == d and q[2] - 15 <= b and q[3] + 15 >= a for q in pit)
    stopint = []; sf = RAW / 'slow' / f'{z["key"]}.npz'; hasb = False
    if sf.exists() and haspit:
        q = np.load(sf); d, t = q['d'], q['t']; hasb = len(t) > 0
        for k in np.unique(d):
            tt = np.unique(t[d == k])
            if not len(tt): continue
            br = np.where(np.diff(tt) > 2)[0]; a = np.r_[0, br + 1]; b = np.r_[br, len(tt) - 1]
            for i, j in zip(a, b):
                x, y = tt[i], tt[j]
                if y - x < 5 or x < T0 + 90 or inpit(k, x, min(y, x + 60)): continue
                S['b_slow_car'].append(x + 5); stopint.append((int(k), x + 5, y))
    iv = [(i['driver_number'], ep(i['date']), i['gap_to_leader']) for i in get(z, 'intervals') or []]; at = np.sort([x[1] for x in iv]); by = {}
    for d, t, g in iv: by.setdefault(d, []).append((t, g))
    for d, v in by.items():
        v.sort(key=lambda x: x[0]); t = [x[0] for x in v]
        for i in range(5, len(t)):
            nx = t[i + 1] if i + 1 < len(t) else T1; g = v[i][1]
            if nx - t[i] > 30 and T0 + 90 < t[i] + 30 < T1 and g not in (0, 0.0, None) and not inpit(d, t[i] - 30, t[i] + 30):
                a, b = np.searchsorted(at, [t[i] + 20, t[i] + 30])
                if b - a >= 5: S['c1_iv_silent'].append(t[i] + 30)
    ng = [(track[i][0], track[i + 1][0] if i + 1 < len(track) else T1) for i in range(len(track)) if track[i][1] != 'GREEN']; byd = {}
    for l in laps: byd.setdefault(l['d'], []).append(l)
    for d, v in byd.items():
        v.sort(key=lambda l: l['n']); hist = []
        for l in v:
            # neutralised = a non-green spell overlapping the lap so far, known at the firing time
            touch = [p for p in pit if p[0] == d and p[1] in (l['n'], l['n'] - 1)]
            if len(hist) >= 3:
                fire = l['s'] + np.median(hist[-3:]) + 20
                if (l['e'] is None or l['e'] > fire) and fire < T1 and not any(p[2] < fire + 5 for p in touch) and not any(a < fire and b > l['s'] for a, b in ng): S['c2_lap_overdue'].append(fire)
            if l['dur'] and l['e'] and not touch and not any(a < l['e'] and b > l['s'] for a, b in ng): hist.append(l['dur'])
    w = np.array(sorted((ep(x['date']), x['rainfall'] or 0, x['track_temperature'], x['air_temperature']) for x in get(z, 'weather') or []), float).reshape(-1, 4)
    for i in range(1, len(w)):
        if w[i, 1] > 0 and w[i - 1, 1] == 0 and T0 <= w[i, 0] <= T1: S['d1_rain_on'].append(w[i, 0])
    tr = np.sort([ep(x['date']) for x in get(z, 'team_radio') or []])
    for i in range(2, len(tr)):
        if tr[i] - tr[i - 2] <= 60 and T0 <= tr[i] <= T1: S['d2_radio'].append(tr[i])
    ld = [min([x['e'] for x in laps if x['n'] == n and x['e']] or [np.inf]) for n in range(1, max(l['n'] for l in laps) + 1)]
    o = dict(z=z, T0=T0, T1=T1, track=track, ev=ev, raw={k: np.sort(v) for k, v in S.items()}, S={k: merge(v) for k, v in S.items()}, stop=stopint, weather=w, n_radio=len(tr), haspit=haspit, hasb=hasb, rc=rc, leader=np.array(ld), pit=pit)
    f.write_bytes(pickle.dumps(o)); return o


def green(o):
    """GREEN intervals inside the race window"""
    tr = o['track']; g = []
    for i, (t, s) in enumerate(tr):
        if s == 'GREEN':
            a = max(t, o['T0']); b = min(tr[i + 1][0] if i + 1 < len(tr) else o['T1'], o['T1'])
            if b > a: g.append((a, b))
    return g


def load_all(): return [build(z) for z in races()]
