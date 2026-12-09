"""Monza 2026 lap-by-lap in-race win probability. Forecast at T_t = moment the leader completes lap t.
Only information timestamped <= T_t is used; session_result is never loaded.
Run:  python -I model.py      (then python -I analyse.py for comparison/outputs)"""
import site
site.addsitedir(site.getusersitepackages())
import json, copy, pickle, time, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent; B = R.parent; RAW = B / 'raw'


def ep(s): return dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
def iso(t): return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def hm(t): return iso(t)[11:19]
def J(n): return json.loads((RAW / n).read_text('utf8'))


NL = 53; N = 5000; SEED = 598; PTS = [0, 1, 2, 3] + list(range(6, NL + 1))
COMPS = ['SOFT', 'MEDIUM', 'HARD']; SLOPE0 = {'SOFT': .06, 'MEDIUM': .04, 'HARD': .02}; SLOPE_SD = .03
drv = {d['driver_number']: d['name_acronym'] for d in J('drivers.json')}
DN = sorted(drv); D = len(DN); IX = {d: i for i, d in enumerate(DN)}; AC = [drv[d] for d in DN]


def load():
    X = {}
    laps = sorted(J('laps.json'), key=lambda r: (r['driver_number'], r['lap_number']))
    st = {(l['driver_number'], l['lap_number']): ep(l['date_start']) for l in laps if l['date_start']}
    X['laps'] = []
    for l in laps:
        if not l['date_start']: continue
        e = st.get((l['driver_number'], l['lap_number'] + 1))
        if e is None: e = ep(l['date_start']) + l['lap_duration'] if l['lap_duration'] else 9e18
        X['laps'].append(dict(d=l['driver_number'], n=l['lap_number'], s=ep(l['date_start']), dur=l['lap_duration'], e=e))
    X['stints'] = [dict(d=s['driver_number'], ls=s['lap_start'], c=s['compound'], a0=s['tyre_age_at_start']) for s in J('stints.json')]
    X['pit'] = [dict(d=p['driver_number'], n=p['lap_number'], exit=ep(p['date']), entry=ep(p['date']) - p['lane_duration']) for p in J('pit.json')]
    X['rc'] = [dict(t=ep(r['date']), m=r['message']) for r in J('race_control.json')]
    X['pos'] = [dict(t=ep(p['date']), d=p['driver_number'], p=p['position']) for p in J('position.json')]
    X['iv'] = [dict(t=ep(i['date']), d=i['driver_number'], g=i['gap_to_leader']) for i in J('intervals.json')]
    X['grid'] = {x['driver_number']: (x['position'], x['lap_duration']) for x in J('starting_grid_q11357.json')}
    return X


def truncate(X, T):
    """Physically remove / garble everything after T: used to prove state() cannot look ahead."""
    Y = copy.deepcopy(X); Y['laps'] = [l for l in Y['laps'] if l['s'] <= T]
    done = {}
    for l in Y['laps']:
        if l['e'] > T: l['dur'] = None; l['e'] = 9e18
        else: done[l['d']] = max(done.get(l['d'], 0), l['n'])
    Y['pit'] = [p for p in Y['pit'] if p['entry'] <= T]
    for p in Y['pit']:
        if p['exit'] > T: p['exit'] = 9e18; p['n'] = -99
    ex = {(p['d'], p['n'] + 1) for p in Y['pit'] if p['exit'] <= T}
    Y['stints'] = [s for s in Y['stints'] if s['ls'] == 1 or s['ls'] <= done.get(s['d'], 0) or (s['d'], s['ls']) in ex]
    for k in ('rc', 'pos', 'iv'): Y[k] = [r for r in Y[k] if r['t'] <= T]
    return Y


def status_at(rc, T):
    s = 'GREEN'
    for r in rc:
        if r['t'] > T: break
        m = r['m']
        if m.startswith('RED FLAG'): s = 'RED'
        elif s == 'RED':
            if m == 'PIT EXIT OPEN': s = 'GREEN'
        elif m == 'SAFETY CAR DEPLOYED': s = 'SC'
        elif m == 'VSC DEPLOYED': s = 'VSC'
        elif m == 'TRACK CLEAR': s = 'GREEN'
    return s


def nongreen(rc, T):
    out = []; cur = None
    for r in rc:
        if r['t'] > T: break
        s = status_at(rc, r['t'])
        if s != 'GREEN' and cur is None: cur = r['t']
        if s == 'GREEN' and cur is not None: out.append((cur, r['t'])); cur = None
    if cur is not None: out.append((cur, T))
    return out


def lap_end_T(X, t):
    if t == 0: return ep('2026-09-06T13:03:00+00:00')  # just before lights-out 13:03:31
    return min(l['e'] for l in X['laps'] if l['n'] == t)


def state(X, t, T, fuel, literal):
    used = [T]
    vis = [l for l in X['laps'] if l['e'] <= T and l['n'] <= t] if t else []
    used += [l['e'] for l in vis]
    done = {d: 0 for d in DN}; cur = {}
    for l in vis: done[l['d']] = max(done[l['d']], l['n'])
    for l in X['laps']:
        if l['s'] <= T: cur[l['d']] = max(cur.get(l['d'], 0), l['s'])
    pits = [p for p in X['pit'] if p['exit'] <= T]; used += [p['exit'] for p in pits]
    inpit = {p['d']: T - p['entry'] for p in X['pit'] if p['entry'] <= T < p['exit']}
    ex = {(p['d'], p['n'] + 1) for p in pits}
    stat = status_at(X['rc'], T)
    run = np.ones(D, bool); pos = np.full(D, 99.); gap = np.full(D, np.nan); comp = np.full(D, -1)
    age = np.zeros(D); owed = np.ones(D, bool); pending = np.zeros(D)
    lead = [l['dur'] for l in vis if l['n'] == t and l['dur']]; lim = max(150, 1.5 * min(lead)) if lead else 1e18
    for d in DN:
        i = IX[d]
        if t and T - cur.get(d, 0) > lim: run[i] = False
        S = sorted((s for s in X['stints'] if s['d'] == d and (s['ls'] == 1 or s['ls'] <= done[d] or (d, s['ls']) in ex)), key=lambda s: s['ls'])
        if S: comp[i] = COMPS.index(S[-1]['c']); age[i] = S[-1]['a0'] + max(0, done[d] + 1 - S[-1]['ls'])
        owed[i] = len({s['c'] for s in S}) < 2
        if d in inpit and stat != 'RED':  # car visibly in the pit lane now: remaining loss + fresh tyre, compound unknown
            pending[i] = (11. if stat in ('SC', 'VSC') else 22.) * max(0, 1 - inpit[d] / 24.); age[i] = 0; owed[i] = False
        if not t: pos[i] = X['grid'][d][0]; gap[i] = .25 * (pos[i] - 1)
    if t:
        for r in X['pos']:
            if r['t'] <= T: pos[IX[r['d']]] = r['p']; used.append(r['t'])
        for r in X['iv']:
            if r['t'] <= T and r['g'] is not None:
                g = r['g']; gap[IX[r['d']]] = 88. * int(g[1]) if isinstance(g, str) else g; used.append(r['t'])
        for i in range(D):
            if np.isnan(gap[i]): gap[i] = .5 * (pos[i] - 1)
        gap[np.argmin(np.where(run, pos, 999))] = 0.
    # ---- pace
    ng = nongreen(X['rc'], T); bad = {(p['d'], k) for p in pits for k in (p['n'], p['n'] + 1)}
    F = [l for l in vis if l['dur'] and l['n'] not in (1, 4, 5, 6) and (l['d'], l['n']) not in bad
         and not any(l['s'] < b and l['e'] > a for a, b in ng)]
    if F:
        md = np.median([l['dur'] for l in F]); F = [l for l in F if l['dur'] < md + 6]
    q = np.array([X['grid'][d][1] for d in DN]); prior = q - q.min()
    slope = np.zeros(3) if literal else np.array([SLOPE0[c] for c in COMPS])
    fe = np.zeros(D); cnt = np.zeros(D); rsd = .6; pm = prior.copy()
    if len(F) >= (60 if literal else 10):
        A = np.zeros((len(F), D + 3)); y = np.zeros(len(F))
        for k, l in enumerate(F):
            s = max((s for s in X['stints'] if s['d'] == l['d'] and s['ls'] <= l['n']), key=lambda s: s['ls'])
            i = IX[l['d']]; A[k, i] = 1; A[k, D + COMPS.index(s['c'])] = s['a0'] + l['n'] - s['ls']
            y[k] = l['dur'] + fuel * l['n']; cnt[i] += 1
        if literal: b = np.linalg.lstsq(A, y, rcond=None)[0]
        else:  # ridge toward slope priors (prior sd .03, residual sd .6)
            Pm = np.zeros((3, D + 3)); Pm[:, D:] = np.eye(3) * .6 / SLOPE_SD
            b = np.linalg.lstsq(np.vstack([A, Pm]), np.r_[y, slope * .6 / SLOPE_SD], rcond=None)[0]
        slope = b[D:]; fe = b[:D]; rs = y - A @ b; dof = max(1, len(F) - (cnt > 0).sum() - 3)
        rsd = float(np.sqrt(((rs ** 2).sum() + 10 * .36) / (dof + 10)))
        ok = cnt > 0; base = np.average((fe - prior)[ok], weights=cnt[ok])
        pm = (cnt * np.where(ok, fe, 0) + 5 * (base + prior)) / (cnt + 5)
    psd = rsd / np.sqrt(cnt + 5)
    assert max(used) <= T + 1e-6, 'LOOK-AHEAD'
    assert all(l['n'] <= t and l['e'] <= T for l in F), 'LOOK-AHEAD lap'
    return dict(t=t, T=T, lap=t, gp=dict(run=run, pos=pos, gap=gap + pending), tyre=dict(comp=comp, age=age, owed=owed),
                pace=dict(mean=pm - pm.min(), sd=psd, slope=slope, rsd=rsd, n=len(F)), stat=stat)


rng = np.random.default_rng(SEED)
Zp = rng.standard_normal((N, D)).astype('f4'); Ze = rng.standard_normal((NL + 1, N, D)).astype('f4')
Us = rng.random((NL + 1, N)); Uk = rng.random((NL + 1, N)); Ud = rng.random((NL + 1, N, D)).astype('f4'); Up = rng.random((N, D))


def simulate(lap, gp, tyre, pace, stat):
    run = gp['run']; cum = np.where(run, gp['gap'], 1e6)[None].repeat(N, 0)
    order = np.argsort(np.where(run, gp['pos'], 900 + np.arange(D)), kind='stable')[None].repeat(N, 0)
    p = pace['mean'] + pace['sd'] * Zp; age = tyre['age'][None].repeat(N, 0).astype(float)
    comp = np.maximum(tyre['comp'], 0)[None].repeat(N, 0).copy(); owed = tyre['owed'][None].repeat(N, 0).copy()
    rem = NL - lap; alt = np.where(tyre['comp'] == 2, 1, 2)
    if rem and stat == 'RED':  # free tyre change + standing restart in current order
        rk = np.argsort(order, 1); cum = np.where(run, .25 * rk, 1e6); comp = np.where(owed, alt, comp); age[:] = 0; owed[:] = False
    stoplap = lap + 1 + np.floor(Up * max(rem, 1)).astype(int); sl = pace['slope']
    for L in range(lap + 1, NL + 1):
        fire = Us[L] < .015; sc = fire & (Uk[L] < .5); vsc = fire & ~sc
        if L == lap + 1 and stat == 'SC': sc[:] = True; vsc[:] = False
        if L == lap + 1 and stat == 'VSC': vsc[:] = True; sc[:] = False
        neu = sc | vsc
        cum = cum + p + sl[comp] * age + .35 * Ze[L]; age += 1
        cum = np.where(cum > 1e5, 1e6, cum); cum = np.where(Ud[L] < .002, 1e6, cum); alive = cum < 1e5
        if neu.any():
            ld = cum.min(1)[:, None]; rk = np.argsort(order, 1)
            cum = np.where(vsc[:, None] & alive, ld + (cum - ld) * .85, cum)
            cum = np.where(sc[:, None] & alive, ld + 1. * rk, cum)
        stop = owed & alive & ((stoplap == L) | neu[:, None])
        if stop.any():
            cum = cum + np.where(stop, np.where(neu[:, None], 11., 22.), 0)
            comp = np.where(stop, alt, comp); age = np.where(stop, 0, age); owed &= ~stop
        c = np.take_along_axis(cum, order, 1)
        for _ in range(D):
            moved = False
            for i in range(D - 1):
                m = c[:, i + 1] < c[:, i] - .4
                if m.any():
                    moved = True
                    for a in (c, order):
                        z = a[m, i].copy(); a[m, i] = a[m, i + 1]; a[m, i + 1] = z
            if not moved: break
    assert not rem or not (owed & (cum < 1e5)).any()
    return np.bincount(order[:, 0], minlength=D) / N


def main(fuel=.05, literal=False, attr=True):
    X = load(); SS = {}
    for t in PTS:
        T = lap_end_T(X, t); SS[t] = state(X, t, T, fuel, literal)
        Z = state(truncate(X, T), t, T, fuel, literal)  # physical-truncation proof at every point
        for k in ('gp', 'tyre', 'pace'):
            for kk, v in SS[t][k].items(): assert np.allclose(v, Z[k][kk], equal_nan=True), (t, k, kk)
        assert SS[t]['stat'] == Z['stat']
    P = {}; AT = []; prev = None
    for t in PTS:
        s = SS[t]; P[t] = simulate(s['lap'], s['gp'], s['tyre'], s['pace'], s['stat'])
        if attr and prev is not None:
            a = SS[prev]
            seq = [('laps_remaining', (a['gp'], a['tyre'], a['pace'], a['stat'])), ('gaps_positions', (s['gp'], a['tyre'], a['pace'], a['stat'])),
                   ('tyre_stop', (s['gp'], s['tyre'], a['pace'], a['stat'])), ('pace', (s['gp'], s['tyre'], s['pace'], a['stat']))]
            q = P[prev]; row = {}
            for nme, arg in seq: r = simulate(s['lap'], *arg); row[nme] = r - q; q = r
            row['track_status'] = P[t] - q
            assert np.allclose(sum(row.values()), P[t] - P[prev]); AT.append((t, prev, row))
        prev = t
        if attr: print(t, hm(s['T']), s['stat'], s['pace']['n'], s['pace']['slope'].round(3), round(s['pace']['rsd'], 2),
                       [(AC[i], round(float(P[t][i]), 3)) for i in np.argsort(-P[t])[:4]], flush=True)
    return dict(SS=SS, P=P, AT=AT)


if __name__ == '__main__':
    t0 = time.time()
    out = main(); out['literal'] = main(0., True, False)['P']
    out['noridge_fuel03'] = main(.03, False, False)['P']
    with open(R / '_cache.pkl', 'wb') as f: pickle.dump(out, f)
    print('sec', time.time() - t0)
