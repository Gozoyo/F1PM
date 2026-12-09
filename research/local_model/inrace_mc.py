"""In-race win-probability Monte Carlo v2 (any race). Every quantity used for a forecast at time T is time-stamped <= T.

STATE  (state(X, T, th)): lap, frac (share of current lap elapsed), stat (GREEN/SC/VSC/RED), run (on track), pos, gap (s to leader), comp, age, owed
       (still owes a second dry compound), mean/sd (race pace, s/lap), slope/slsd (tyre degradation per compound), NL (scheduled laps).
PARAMETERS (fit(training races)): fuel (s/lap), tau (between-race sd of slopes), rsd, sig_e (per-lap noise), beta_q, tau_d (pace vs quali gap),
       pit_green, pit_neu (s), vsc_factor, hazards h_sc h_vsc h_red h_dnf (per lap), sd_start (places), dflt_net.
CONSTANTS set a priori, never fitted: PASS 0.4 s, HSTOP 0.2, N 5000 paths, SEED 598, SC bunching 1 s per car, grid spacing 0.25 s.
PRIORS from the race weekend itself: practice long-run slopes (FP2; FP1 + sprint on sprint weekends), qualifying gaps, starting grid.
session_result of the race being forecast is never read here. RED_FIX=False reproduces the one-time Monza run; True = corrected running-car flag."""
import json, copy, datetime as dt
from pathlib import Path
import numpy as np
REV = Path(__file__).resolve().parent.parent; N = 5000; SEED = 598; NINE = 9e18; RED_FIX = False
COMPS = ['SOFT', 'MEDIUM', 'HARD']
NLAPS = dict(BEL=44, HUN=70, DUT=72, ITA=53, SPA=57, AZE=51, BAH=55, SIN=62, UNIS=56)  # scheduled distance
QKEY = dict(BEL=11330, HUN=11338, DUT=11349, ITA=11357, SPA=11365, AZE=11373, BAH=11730, SIN=11384, UNIS=11392)
_OLD = REV / 'beat_market' / 'raw'; _NEW = REV / 'austin' / 'raw'; _o = ('BEL', 'HUN', 'DUT')
DIR = {c: _OLD / 'b' / c for c in _o} | {'ITA': REV / 'monza_inrace' / 'raw'} | {c: _NEW / 'b' / c for c in ('SPA', 'AZE', 'BAH', 'SIN', 'UNIS')}
FPDIR = {c: _OLD / 'b' / c for c in _o + ('ITA',)} | {c: _NEW / 'b' / c for c in ('SPA', 'AZE', 'BAH', 'SIN', 'UNIS')}
KALSHI = {c: (_OLD / 'b' / c / 'kalshi', f'KXF1RACE-{c}GP26') for c in _o} | {'ITA': (REV / 'monza_inrace' / 'raw' / 'kalshi', 'KXF1RACE-ITAGP26')} |          {c: (_NEW / 'kalshi' / c, f'KXF1RACE-{c}' + ('GP26' if c in ('SPA', 'AZE') else '26')) for c in ('SPA', 'AZE', 'BAH', 'SIN', 'UNIS')}
GRID = lambda c: (_OLD if c in _o + ('ITA',) else _NEW) / 'a' / f'starting_grid_{QKEY[c]}.json'
PASS = .4      # passing threshold (s)
HSTOP = .2     # per-lap chance of a green stop once it pays for itself
ep = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
hm = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%H:%M:%S')
JJ = lambda p: json.loads(Path(p).read_text('utf8'))


def load(c):
    d = DIR[c]; X = dict(code=c, NL=NLAPS[c])
    drv = {x['driver_number']: x['name_acronym'] for x in JJ(d / 'drivers.json')}
    X['DN'] = sorted(drv); X['AC'] = [drv[k] for k in X['DN']]; X['IX'] = {k: i for i, k in enumerate(X['DN'])}
    laps = [l for l in JJ(d / 'laps.json') if l['date_start'] and l['driver_number'] in drv]
    st = {(l['driver_number'], l['lap_number']): ep(l['date_start']) for l in laps}; X['laps'] = []
    X['T0'] = float(np.median([ep(l['date_start']) for l in laps if l['lap_number'] == 1]))
    for l in laps:
        k = (l['driver_number'], l['lap_number']); e = st.get((k[0], k[1] + 1))
        if e is None: e = st[k] + l['lap_duration'] if l['lap_duration'] else NINE
        X['laps'].append(dict(d=k[0], n=k[1], s=st[k], dur=l['lap_duration'], e=e))
    X['stints'] = [dict(d=s['driver_number'], ls=s['lap_start'], c=s['compound'], a0=s['tyre_age_at_start'] or 0)
                   for s in JJ(d / 'stints.json') if s['compound'] in COMPS]
    X['pit'] = [dict(d=p['driver_number'], n=p['lap_number'], exit=ep(p['date']), entry=ep(p['date']) - p['lane_duration'], lane=p['lane_duration'])
                for p in JJ(d / 'pit.json') if p['lane_duration']]
    X['rc'] = [dict(t=ep(r['date']), m=r['message'] or '') for r in JJ(d / 'race_control.json')]
    X['pos'] = [dict(t=ep(p['date']), d=p['driver_number'], p=p['position']) for p in JJ(d / 'position.json') if p['driver_number'] in drv]
    X['iv'] = [dict(t=ep(i['date']), d=i['driver_number'], g=i['gap_to_leader']) for i in JJ(d / 'intervals.json') if i['driver_number'] in drv]
    X['grid'] = {x['driver_number']: (x['position'], x['lap_duration']) for x in JJ(GRID(c))}
    best = min(v[1] for v in X['grid'].values() if v[1]); g = lambda k: X['grid'].get(k, (22, None))
    X['qgap'] = np.array([min(3., g(k)[1] - best) if g(k)[1] else 3. for k in X['DN']])
    X['gpos'] = np.array([g(k)[0] for k in X['DN']], float); X['qbest'] = best
    X['fp'] = fp_net(c); prep(X); return X


def prep(X):
    """index arrays for fast causal look-ups"""
    X['status'] = status_track(X)
    for k, v in (('pos', 'p'), ('iv', 'g')):
        X['_' + k] = {d: ([], []) for d in X['DN']}
        for r in sorted(X[k], key=lambda r: r['t']):
            if r[v] is not None: X['_' + k][r['d']][0].append(r['t']); X['_' + k][r['d']][1].append(r[v])
    X['_ivt'] = np.sort([r['t'] for r in X['iv']])


def truncate(X, T):
    """Physically remove everything after T: proves state() cannot look ahead."""
    Y = copy.deepcopy({k: v for k, v in X.items() if not k.startswith('_')}); Y['laps'] = [l for l in Y['laps'] if l['s'] <= T]; done = {}
    for l in Y['laps']:
        if l['e'] > T: l['dur'] = None; l['e'] = NINE
        else: done[l['d']] = max(done.get(l['d'], 0), l['n'])
    Y['pit'] = [p for p in Y['pit'] if p['entry'] <= T]
    for p in Y['pit']:
        if p['exit'] > T: p['exit'] = NINE  # the car is visibly in the lane on its lap n; only the exit time is unknown
    ex = {(p['d'], p['n'] + 1) for p in Y['pit'] if p['exit'] <= T}
    Y['stints'] = [s for s in Y['stints'] if s['ls'] == 1 or s['ls'] <= done.get(s['d'], 0) or (s['d'], s['ls']) in ex]
    for k in ('rc', 'pos', 'iv'): Y[k] = [r for r in Y[k] if r['t'] <= T]
    prep(Y); return Y


def status_track(X):
    """[(t, status)], causal. RED ends at PIT EXIT OPEN after the resume procedure, or when a car completes a lap under 2 x best qualifying lap."""
    out = [(0., 'GREEN')]; s = 'GREEN'; red0 = None; sst = False
    ev = [(r['t'], 0, r['m']) for r in X['rc']] + [(l['e'], 1, l['dur'] or l['e'] - l['s']) for l in X['laps'] if l['e'] < NINE]
    for t, k, m in sorted(ev, key=lambda z: (z[0], z[1])):
        o = s
        if k == 0:
            if m.startswith('RED FLAG'): s = 'RED'; red0 = t; sst = False
            elif s == 'RED':
                if m.startswith(('STANDING START', 'ROLLING START')): sst = True
                if m == 'PIT EXIT OPEN' and t > red0 + 60 and sst: s = 'GREEN'
            elif m == 'SAFETY CAR DEPLOYED': s = 'SC'
            elif m == 'VSC DEPLOYED': s = 'VSC'
            elif m == 'TRACK CLEAR': s = 'GREEN'
        elif s == 'RED' and sst and m < 2 * X['qbest']: s = 'GREEN'
        if s != o: out.append((t, s))
    return out


def stat_at(X, T): return [s for t, s in X['status'] if t <= T][-1]


def nongreen(X, T):
    out = []; tr = [z for z in X['status'] if z[0] <= T]
    for i, (t, s) in enumerate(tr):
        if s != 'GREEN': out.append((t, tr[i + 1][0] if i + 1 < len(tr) else T))
    return out


# ---------------------------------------------------------------- FP2 long runs
def fp_net(c):
    """net slope (deg - fuel, s/lap) by compound from practice long runs: dur = stint FE + net_c * tyre age. Returns {comp: (net, se)}"""
    A = []; base = FPDIR[c]; src = ('FP2',) if (base / 'FP2_laps.json').exists() else ('FP1', 'SPRINT'); fe = 0
    for s in src:
        lp = {}
        for l in JJ(base / f'{s}_laps.json'):
            if l['lap_duration'] and not l['is_pit_out_lap']: lp.setdefault(l['driver_number'], {})[l['lap_number']] = l['lap_duration']
        for x in JJ(base / f'{s}_stints.json'):
            if x['compound'] not in COMPS or not x['lap_start'] or not x['lap_end'] or x['lap_end'] - x['lap_start'] + 1 < 6: continue
            z = [(n, lp.get(x['driver_number'], {}).get(n)) for n in range(x['lap_start'] + 1, x['lap_end'])]; z = [(n, v) for n, v in z if v]
            if len(z) < 5: continue
            md = np.median([v for _, v in z]); z = [(n, v) for n, v in z if abs(v / md - 1) < .02]
            if len(z) < 5: continue
            for n, v in z: A.append((fe, COMPS.index(x['compound']), (x['tyre_age_at_start'] or 0) + n - x['lap_start'], v))
            fe += 1
    if not A: return dict(net={}, n_stints=0, n_laps=0, src=src)
    a = np.array(A); M = np.zeros((len(a), fe + 3)); M[np.arange(len(a)), a[:, 0].astype(int)] = 1; M[np.arange(len(a)), fe + a[:, 1].astype(int)] = a[:, 2]
    use = [j for j in range(fe + 3) if M[:, j].any()]; b, *_ = np.linalg.lstsq(M[:, use], a[:, 3], rcond=None); rs = a[:, 3] - M[:, use] @ b
    s2 = rs @ rs / max(1, len(a) - len(use)); C = s2 * np.linalg.pinv(M[:, use].T @ M[:, use])
    return dict(net={COMPS[j - fe]: (float(b[k]), float(np.sqrt(C[k, k]))) for k, j in enumerate(use) if j >= fe}, n_stints=fe, n_laps=len(a), src=src, rsd=float(np.sqrt(s2)))


def net_prior(X, dflt):
    f = X['fp']['net']; m = np.mean([v[0] for v in f.values()]) if f else dflt
    return np.array([f[c][0] if c in f else m for c in COMPS]), np.array([f[c][1] if c in f else .1 for c in COMPS])


# ---------------------------------------------------------------- training fits
def stint_of(X, d, n):
    s = [s for s in X['stints'] if s['d'] == d and s['ls'] <= n]
    return max(s, key=lambda s: s['ls']) if s else None


def green_laps(X, T=NINE):
    ng = nongreen(X, T); bad = {(p['d'], k) for p in X['pit'] if p['entry'] <= T for k in (p['n'], p['n'] + 1)}; F = []
    for l in X['laps']:
        if l['e'] > T or not l['dur'] or l['n'] == 1 or (l['d'], l['n']) in bad or any(l['s'] < b and l['e'] > a for a, b in ng): continue
        F.append(l)
    if F:
        md = np.median([l['dur'] for l in F]); F = [l for l in F if l['dur'] < md + 6]
    o = []
    for l in F:
        s = stint_of(X, l['d'], l['n'])
        if s: o.append((X['IX'][l['d']], COMPS.index(s['c']), s['a0'] + l['n'] - s['ls'], l['n'], l['dur'], l['d']))
    return o


def fit(Xs):
    """All structural parameters, from training races only."""
    th = {}; G = [green_laps(X) for X in Xs]; dflt = float(np.mean([v[0] for X in Xs for v in X['fp']['net'].values()]))
    nD = [len(X['DN']) for X in Xs]; off = np.cumsum([0] + nD); P = off[-1]; nR = len(Xs); fi = P + 3 * nR; rows = [(r, *z) for r, g in enumerate(G) for z in g]
    A = np.zeros((len(rows), fi + 1)); y = np.zeros(len(rows))
    for k, (r, i, c, a, n, v, _) in enumerate(rows): A[k, off[r] + i] = 1; A[k, P + 3 * r + c] = a; A[k, fi] = -n; y[k] = v
    Pr = [net_prior(X, dflt) for X in Xs]; tau = .03; rsd = .6; seen = [[any(z[1] == c for z in g) for c in range(3)] for g in G]
    for _ in range(8):
        B, z = [], []
        for r, (m, se) in enumerate(Pr):
            for c in range(3):
                s = np.sqrt(se[c] ** 2 + tau ** 2); q = np.zeros(fi + 1); q[P + 3 * r + c] = 1; q[fi] = -1; B.append(q * rsd / s); z.append(m[c] * rsd / s)
        M = np.vstack([A, B, 1e-6 * np.eye(fi + 1)]); b = np.linalg.lstsq(M, np.r_[y, z, np.zeros(fi + 1)], rcond=None)[0]; rs = y - A @ b
        rsd = float(np.sqrt(rs @ rs / (len(y) - P)))
        dv = [(b[P + 3 * r + c] - b[fi] - Pr[r][0][c]) ** 2 - Pr[r][1][c] ** 2 for r in range(nR) for c in range(3) if seen[r][c] and COMPS[c] in Xs[r]['fp']['net']]
        tau = float(np.sqrt(max(np.mean(dv), .01 ** 2)))
    C = np.linalg.pinv(M.T @ M) * rsd ** 2
    th.update(fuel=float(b[fi]), fuel_se=float(np.sqrt(C[fi, fi])), tau=tau, rsd=rsd, dflt_net=dflt,
              race_slopes={X['code']: b[P + 3 * r:P + 3 * r + 3].round(4).tolist() for r, X in enumerate(Xs)}, fp_net={X['code']: X['fp'] for X in Xs})
    # per-lap noise from 5-lap block sums (allows autocorrelated residuals)
    bl = []; ser = {}
    for k, z in enumerate(rows): ser.setdefault((z[0], z[1]), []).append(rs[k])
    for v in ser.values():
        v = np.array(v); v = v - v.mean(); bl += [v[j:j + 5].sum() for j in range(0, len(v) - 4, 5)]
    th['sig_e'] = float(np.std(bl) / np.sqrt(5))
    # driver race pace vs qualifying gap
    xs, ys = [], []
    for r, X in enumerate(Xs):
        cnt = np.bincount([z[0] for z in G[r]], minlength=nD[r]); ok = cnt >= 10; f = b[off[r]:off[r] + nD[r]][ok]; q = X['qgap'][ok]
        xs += list(q - q.mean()); ys += list(f - f.mean())
    xs, ys = np.array(xs), np.array(ys); bq = float(xs @ ys / (xs @ xs)); th['beta_q'] = bq; th['tau_d'] = float(np.sqrt(np.mean((ys - bq * xs) ** 2)))
    # pit losses
    gl, nl, detail = [], [], []
    for r, X in enumerate(Xs):
        D = {(l['d'], l['n']): l for l in X['laps']}; pl = {(p['d'], p['n'] + j) for p in X['pit'] for j in (0, 1)}; ng = nongreen(X, NINE)
        for p in X['pit']:
            a, z = D.get((p['d'], p['n'])), D.get((p['d'], p['n'] + 1))
            if p['lane'] > 60 or p['n'] <= 1 or not a or not z or not a['dur'] or not z['dur'] or z['e'] >= NINE: continue
            se = stat_at(X, p['entry']); i = X['IX'][p['d']]; S = [stint_of(X, p['d'], n) for n in (p['n'], p['n'] + 1)]
            if not any(a['s'] < e and z['e'] > s for s, e in ng):
                if None in S: continue
                ex = sum(b[off[r] + i] + b[P + 3 * r + COMPS.index(s['c'])] * (s['a0'] + n - s['ls']) - b[fi] * n for s, n in zip(S, (p['n'], p['n'] + 1)))
                gl.append(a['dur'] + z['dur'] - ex)
            elif se in ('SC', 'VSC'):
                oth = []
                for d in X['DN']:
                    ks = [(d, p['n']), (d, p['n'] + 1)]
                    if all(k in D and D[k]['dur'] and k not in pl for k in ks) and abs(D[ks[0]]['s'] - a['s']) < 30: oth.append(sum(D[k]['dur'] for k in ks))
                if len(oth) >= 2: nl.append(a['dur'] + z['dur'] - np.median(oth)); detail.append((X['code'], p['d'], p['n'], se, round(float(nl[-1]), 1)))
    th['pit_green'] = float(np.median(gl)); th['n_green'] = len(gl); th['n_neu'] = len(nl); th['neu_detail'] = detail
    th['pit_neu'] = float(np.clip(np.median(nl), 0, th['pit_green'])) if len(nl) >= 3 else .5 * th['pit_green']
    # VSC gap factor (gap to leader at end / at start, cars and leader not pitting)
    x, yv = [], []
    for X in Xs:
        tr = X['status']
        for j, (t, s) in enumerate(tr):
            if s != 'VSC' or j + 1 >= len(tr): continue
            e = tr[j + 1][0]; pitted = {p['d'] for p in X['pit'] if p['exit'] > t - 30 and p['entry'] < e + 30}
            if min(X['DN'], key=lambda k: asof(X['_pos'][k], t, 99)) in pitted: continue
            for d in X['DN']:
                u, w = gap_raw(X, d, t), gap_raw(X, d, e)
                if d not in pitted and u and w and 0 < u < 40 and w < 60: x.append(u); yv.append(w)
    th['vsc_factor'] = float(np.clip(np.dot(x, yv) / np.dot(x, x), .3, 1.)) if len(x) >= 5 else 1.; th['n_vsc'] = len(x)
    # hazards (+0.5 smoothing), DNF, start noise
    LT = sum(X['NL'] for X in Xs); cnt = lambda s: sum(q == s for X in Xs for _, q in X['status'])
    th['h_sc'], th['h_vsc'], th['h_red'] = [(cnt(s) + .5) / (LT + 1) for s in ('SC', 'VSC', 'RED')]
    last = lambda X, d: max((l['n'] for l in X['laps'] if l['d'] == d and l['e'] < NINE), default=0)
    dn = sum(last(X, d) < X['NL'] - 4 for X in Xs for d in X['DN']); dl = sum(len(X['laps']) for X in Xs)
    th['h_dnf'] = (dn + .5) / dl; th['n_dnf'] = dn; ch = []
    for X in Xs:
        for d in X['DN']:
            e = [l['e'] for l in X['laps'] if l['d'] == d and l['n'] == 1 and l['e'] < NINE]
            if e: ch.append(asof(X['_pos'][d], e[0] + 2, np.nan) - X['gpos'][X['IX'][d]])
    ch = np.array(ch, float); ch = ch[~np.isnan(ch)]; th['sd_start'] = float(np.std(ch)); th['n_start'] = len(ch); return th


def asof(tv, T, dflt):
    j = np.searchsorted(tv[0], T, 'right'); return tv[1][j - 1] if j else dflt


def gap_raw(X, d, T):
    g = asof(X['_iv'][d], T, None); return None if g is None or isinstance(g, str) else g


# ---------------------------------------------------------------- live state
def state(X, T, th):
    D = len(X['DN']); IX = X['IX']; NL = X['NL']; stat = stat_at(X, T)
    done = {d: 0 for d in X['DN']}
    for l in X['laps']:
        if l['e'] <= T: done[l['d']] = max(done[l['d']], l['n'])
    t = min(max(done.values()), NL); ts = min([l['s'] for l in X['laps'] if l['n'] == t + 1 and l['s'] <= T], default=T if t else X['T0'])
    frac = 0. if stat == 'RED' else float(np.clip((T - ts) / ((1.05 if stat == 'GREEN' else 1.5) * X['qbest']), 0, .95))
    pits = [p for p in X['pit'] if p['exit'] <= T]; inpit = {p['d']: T - p['entry'] for p in X['pit'] if p['entry'] <= T < p['exit']}; ex = {(p['d'], p['n'] + 1) for p in pits}
    run = np.ones(D, bool); pos = np.full(D, 99.); gap = np.full(D, np.nan); comp = np.full(D, -1); age = np.zeros(D); owed = np.ones(D, bool); pend = np.zeros(D)
    j = np.searchsorted(X['_ivt'], T, 'right'); glast = X['_ivt'][j - 1] if j else 0; redT = [a for a, s in X['status'] if s == 'RED' and a <= T]
    ref = min(glast, redT[-1] + 1.5 * X['qbest']) if stat == 'RED' and redT else glast
    for d in X['DN']:
        i = IX[d]; k = np.searchsorted(X['_iv'][d][0], T, 'right'); last = X['_iv'][d][0][k - 1] if k else 0
        g = asof(X['_iv'][d], T, None); pos[i] = asof(X['_pos'][d], T, X['gpos'][i])
        # live gap feed for this car has stopped -> out. The feed sends the leader only about once a lap, so a leader gets a longer limit.
        if T > X['T0'] + 90 and last < ref - (2.5 * X['qbest'] if pos[i] == 1 or g == 0 else 75): run[i] = False
        if RED_FIX and stat == 'RED':  # flag frozen at the red; later, a car that never came into the pit lane is out
            run[i] = not (T > X['T0'] + 90 and last < redT[-1] - 75) and not (T > redT[-1] + 300 and not any(q['d'] == d and redT[-1] - 60 <= q['entry'] <= T for q in X['pit']))
        S = sorted((s for s in X['stints'] if s['d'] == d and (s['ls'] == 1 or s['ls'] <= done[d] or (d, s['ls']) in ex)), key=lambda s: s['ls'])
        if S: comp[i] = COMPS.index(S[-1]['c']); age[i] = S[-1]['a0'] + max(0, done[d] + 1 - S[-1]['ls'])
        owed[i] = len({s['c'] for s in S}) < 2
        if d in inpit and stat != 'RED':  # in the lane now: remaining fitted loss, fresh tyre
            pend[i] = (th['pit_neu'] if stat in ('SC', 'VSC') else th['pit_green']) * max(0, 1 - inpit[d] / 24.); age[i] = 0; owed[i] = False
        if g is not None and T > X['T0']: gap[i] = 1.03 * X['qbest'] * int(g[1:].split()[0]) if isinstance(g, str) else g
    for i in range(D):
        if np.isnan(gap[i]): gap[i] = .5 * (pos[i] - 1)
    gap[np.argmin(np.where(run, pos, 999))] = 0.
    # ---- pace regression with FP2 ridge priors and the fixed training-race fuel term
    F = green_laps(X, T); m, se = net_prior(X, th['dflt_net']); sl0 = m + th['fuel']; ssd = np.sqrt(se ** 2 + th['tau'] ** 2); r0 = th['rsd']
    fe = np.zeros(D); cnt = np.zeros(D); prior = th['beta_q'] * X['qgap']; pm = prior.copy(); slope = sl0; slsd = ssd; kq = th['sig_e'] ** 2 / th['tau_d'] ** 2
    if len(F) >= 10:
        A = np.zeros((len(F), D + 3)); y = np.zeros(len(F))
        for k, (i, c, a, n, v, _) in enumerate(F): A[k, i] = 1; A[k, D + c] = a; y[k] = v + th['fuel'] * n; cnt[i] += 1
        Pm = np.zeros((3, D + 3)); Pm[:, D:] = np.diag(r0 / ssd); M = np.vstack([A, Pm, 1e-6 * np.eye(D + 3)])
        b = np.linalg.lstsq(M, np.r_[y, sl0 * r0 / ssd, np.zeros(D + 3)], rcond=None)[0]; slope = b[D:]; fe = b[:D]
        slsd = np.sqrt(np.diag(np.linalg.pinv(M.T @ M))[D:]) * r0; ok = cnt > 0; base = np.average((fe - prior)[ok], weights=cnt[ok])
        pm = (cnt * np.where(ok, fe, 0) + kq * (base + prior)) / (cnt + kq)
    psd = th['sig_e'] / np.sqrt(cnt + kq)
    return dict(T=T, lap=t, frac=frac, stat=stat, run=run, pos=pos, gap=gap + pend, comp=comp, age=age, owed=owed, mean=pm - pm.min(), sd=psd,
                slope=slope, slsd=slsd, NL=NL, fresh=T < X['T0'] + 5, n=len(F))


_Z = {}


def draws(D):
    if D not in _Z:
        g = np.random.default_rng(SEED); n = 74
        _Z[D] = dict(p=g.standard_normal((N, D)).astype('f4'), e=g.standard_normal((n, N, D)).astype('f4'), u=g.random((n, N)), d=g.random((n, N, D)).astype('f4'),
                     s=g.random((N, D)), st=g.random((n, N, D)).astype('f4'), sl=g.standard_normal((N, 3)).astype('f4'), r=g.standard_normal((N, D)).astype('f4'))
    return _Z[D]


def simulate(s, th):
    D = len(s['run']); Z = draws(D); run = s['run']; NL = s['NL']; lap = s['lap']; rem = NL - lap; rw = np.arange(N)[:, None]
    cum = np.where(run, s['gap'], 1e6)[None].repeat(N, 0)
    order = np.argsort(np.where(run, s['pos'], 900 + np.arange(D)), kind='stable')[None].repeat(N, 0)
    if rem == 0: return (np.bincount(order[:, 0], minlength=D) + .5) / (N + .5 * D)
    p = s['mean'] + s['sd'] * Z['p']; age = s['age'][None].repeat(N, 0).astype(float); comp = np.maximum(s['comp'], 0)[None].repeat(N, 0).copy()
    owed = s['owed'][None].repeat(N, 0).copy(); alt = np.where(s['comp'] == 2, 1, 2); sl = np.maximum(s['slope'] + s['slsd'] * Z['sl'], 0.)

    def grid_start(mask):  # standing start: current order plus fitted start-position noise
        nonlocal order, cum
        rk = np.argsort(order, 1).astype(float); al = cum < 1e5; o2 = np.argsort(np.where(al, rk + th['sd_start'] * Z['r'], 900 + rk), 1, kind='stable')
        r2 = np.argsort(o2, 1); order = np.where(mask[:, None], o2, order); cum = np.where(mask[:, None] & al, .25 * r2, cum)
    if s['stat'] == 'RED':
        grid_start(np.ones(N, bool)); comp = np.where(owed, alt, comp); age[:] = 0; owed[:] = False
    elif s['fresh']: grid_start(np.ones(N, bool))
    stoplap = lap + 1 + np.floor(Z['s'] * rem).astype(int); hs, hv, hr = th['h_sc'], th['h_vsc'], th['h_red']; w = 1 - s['frac']
    for L in range(lap + 1, NL + 1):
        u = Z['u'][L]; f = w if L == lap + 1 else 1.
        sc = u < hs * f; vsc = (u >= hs * f) & (u < (hs + hv) * f); red = (u >= (hs + hv) * f) & (u < (hs + hv + hr) * f)
        if L == lap + 1 and s['stat'] in ('SC', 'VSC'): sc = np.full(N, s['stat'] == 'SC'); vsc = ~sc; red = np.zeros(N, bool)
        neu = sc | vsc; s_l = sl[rw, comp]; left = NL - L + 1
        cum = cum + f * (p + s_l * age) + np.sqrt(f) * th['sig_e'] * Z['e'][L]; age += 1
        cum = np.where(cum > 1e5, 1e6, cum); cum = np.where(Z['d'][L] < th['h_dnf'] * f, 1e6, cum); alive = cum < 1e5
        if neu.any():
            ld = cum.min(1)[:, None]; rk = np.argsort(order, 1)
            cum = np.where(vsc[:, None] & alive, ld + (cum - ld) * th['vsc_factor'], cum); cum = np.where(sc[:, None] & alive, ld + 1. * rk, cum)
        if red.any():
            m = red[:, None]; grid_start(red); comp = np.where(m & owed, alt, comp); age = np.where(m, 0, age); owed = owed & ~m
        # cheap-stop rule: a stop is taken when the tyre-offset gain over the remaining laps exceeds the fitted loss under the current status
        gain = s_l * age * left; pays = np.where(neu[:, None], gain > th['pit_neu'], (gain > th['pit_green']) & (Z['st'][L] < HSTOP))
        stop = alive & ~red[:, None] & ((owed & ((stoplap == L) | neu[:, None])) | pays)
        if stop.any():
            cum = cum + np.where(stop, np.where(neu[:, None], th['pit_neu'], th['pit_green']), 0); comp = np.where(stop & owed, alt, comp)
            age = np.where(stop, 0, age); owed &= ~stop
        c = np.take_along_axis(cum, order, 1)
        for _ in range(D):
            mv = False
            for i in range(D - 1):
                m = c[:, i + 1] < c[:, i] - PASS
                if m.any():
                    mv = True
                    for a in (c, order):
                        z = a[m, i].copy(); a[m, i] = a[m, i + 1]; a[m, i + 1] = z
            if not mv: break
    cnt = np.bincount(order[:, 0], minlength=D); return (cnt + .5) / (N + .5 * D)


def minutes(X):
    f = [r['t'] for r in X['rc'] if r['m'].startswith('CHEQUERED')][0]
    return np.arange(np.ceil(X['T0'] / 60) * 60, np.floor(f / 60) * 60 + 1, 60)
