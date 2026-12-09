"""Arm A: bug-fixed copy of local_model/inrace_mc.py (loaders, status track, truncate, green_laps are used from there through core/panel).
race_stats(X)         per-race sufficient statistics (independent of the training set)
fit(S26, SH)          parameters from 2026 training races + 2023-25 races (no winner labels)
state(X,T,th,minute)  causal state: pit-lane compound, entry-status pit loss, owed flag, pooled wear; minute=True -> interval/line-crossing state
sim_a (v2 engine with fixes 1-3), sim_b (A3: held-up cars, SC length, empirical stop rule)"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys; from pathlib import Path
A = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; REV = A.parents[1]; sys.path.insert(0, str(REV / 'inrace_v3' / 'core')); sys.path.insert(0, str(REV / 'local_model'))
import panel as Q, numpy as np, pickle, warnings
M = Q.M; COMPS = M.COMPS; NINE = M.NINE; SEED = 598; CA = A / 'cache'; CA.mkdir(exist_ok=True)
HYP = dict(pas=1.0, sigm=1.0, psdm=1.0, tw=.3, stick=.3, hl=1e9, scgap=.7, pm=0, ps=.3, lt=1)   # defaults; A3 values are in hyp.json (chosen on 2023-25)
K = 6   # race features: age*S, age*M, age*H, offset S, offset H (rel. MEDIUM), lap number


# ------------------------------------------------------------------ helpers
def laps_by(X):
    """per driver sorted completed laps {d: [(n, e)]}, first line crossing per lap, all line crossings per lap"""
    if '_lb' not in X:
        lb = {d: [] for d in X['DN']}
        for l in X['laps']:
            if l['e'] < NINE: lb[l['d']].append((l['n'], l['e']))
        ln = {}; ns = {}
        for d, v in lb.items():
            for n, e in v: ln[n] = min(ln.get(n, NINE), e); ns.setdefault(n, []).append(e)
        X['_ld'] = ln; X['_le'] = {(d, n): e for d, v in lb.items() for n, e in v}; X['_lns'] = {n: np.sort(v) for n, v in ns.items()}
        X['_lb'] = {d: sorted(v) for d, v in lb.items()}
    return X['_lb']


def traffic(X, d, n):
    """car d finished lap n within 1.2 s of the car ahead"""
    laps_by(X); e = X['_le'].get((d, n))
    if e is None: return False
    v = X['_lns'][n]; j = np.searchsorted(v, e - 1e-6); return bool(j > 0 and e - v[j - 1] < 1.2)


def feats(c, a, n):
    x = np.zeros(K); x[c] = a
    if c == 0: x[3] = 1
    if c == 2: x[4] = 1
    x[5] = n; return x


def lap_rows(X, T=NINE):
    """clean green laps, per-driver outlier filter: (i, comp, age, lap, dur, traffic)"""
    F = M.green_laps(X, T)
    if not F: return []
    md = {}
    for z in F: md.setdefault(z[0], []).append(z[4])
    md = {i: np.median(v) for i, v in md.items()}
    return [(z[0], z[1], z[2], z[3], z[4], traffic(X, z[5], z[3])) for z in F if z[4] < md[z[0]] + 2.5]


def visible_stints(X, d, done, ex):
    return sorted((s for s in X['stints'] if s['d'] == d and (s['ls'] == 1 or s['ls'] <= done or (d, s['ls']) in ex)), key=lambda s: s['ls'])


def hfeat(owed, age, rem, NL, comp, wear, vsc=0.):
    """stop-model features (broadcast). age, rem in laps; wear = expected s/lap lost against a new tyre"""
    a = age / NL; r = rem / NL; S = comp == 0; H = comp == 2; w = np.clip(wear, 0, 4)
    return [owed * 1., a, a * a, r, r * r, owed * r, owed * a, S * 1., H * 1., S * a, H * a, np.clip(w * rem / 22., 0, 6), owed * np.clip(1 - r / .12, 0, 1), (r < .12) * 1., vsc * np.ones_like(a)]


# ------------------------------------------------------------------ per-race statistics
def race_stats(X):
    f = CA / f'rs_{X["code"].replace(" ", "_")}.pkl'
    if f.exists(): return pickle.loads(f.read_bytes())
    o = dict(code=X['code'], NL=X['NL'], D=len(X['DN'])); R = lap_rows(X); D = o['D']
    Fm = np.array([feats(c, a, n) for i, c, a, n, v, t in R]).reshape(-1, K); y = np.array([r[4] for r in R]); ix = np.array([r[0] for r in R], int); w = np.array([.3 if r[5] else 1. for r in R])
    cnt = np.bincount(ix, w, D) if len(R) else np.zeros(D); Xb = np.zeros((D, K)); yb = np.zeros(D)
    for i in range(D):
        m = ix == i
        if m.any(): Xb[i] = np.average(Fm[m], axis=0, weights=w[m]); yb[i] = np.average(y[m], weights=w[m])
    Fd = Fm - Xb[ix]; yd = y - yb[ix]; XtX = (Fd * w[:, None]).T @ Fd; Xty = Fd.T @ (w * yd)
    b = np.linalg.solve(XtX + 1e-3 * np.eye(K), Xty); rs = yd - Fd @ b; bl = []
    for i in range(D):
        v = rs[ix == i]; bl += [v[j:j + 5].sum() for j in range(0, len(v) - 4, 5)]
    o.update(XtX=XtX, Xty=Xty, cnt=cnt, Xb=Xb, yb=yb, n=len(R), rsd=float(np.std(rs)) if len(R) else .6, sig=float(np.std(bl) / 5 ** .5) if len(bl) > 10 else np.nan, qgap=X['qgap'], qok=not X.get('qbest_from_race', False), fp=X['fp']['net'])
    # pit losses
    D_ = {(l['d'], l['n']): l for l in X['laps']}; pl = {(p['d'], p['n'] + j) for p in X['pit'] for j in (0, 1)}; ng = M.nongreen(X, NINE); G, SC, VS, lane = [], [], [], []; gr = {}
    for z in R: gr.setdefault(z[0], []).append((z[3], z[4]))
    for p in X['pit']:
        a, z = D_.get((p['d'], p['n'])), D_.get((p['d'], p['n'] + 1))
        if p['lane'] > 60 or p['n'] <= 1 or not a or not z or not a['dur'] or not z['dur'] or z['e'] >= NINE: continue
        se = M.stat_at(X, p['entry'])
        if not any(a['s'] < e and z['e'] > s for s, e in ng):
            q = gr.get(X['IX'][p['d']], []); bf = [v for n, v in q if 0 < p['n'] - n <= 5]; af = [v for n, v in q if 0 < n - p['n'] - 1 <= 5]
            if bf and af: G.append(a['dur'] + z['dur'] - np.median(bf) - np.median(af)); lane.append(p['lane'])
        elif se in ('SC', 'VSC'):
            oth = []
            for d in X['DN']:
                ks = [(d, p['n']), (d, p['n'] + 1)]
                if all(k in D_ and D_[k]['dur'] and k not in pl for k in ks) and abs(D_[ks[0]]['s'] - a['s']) < 30: oth.append(sum(D_[k]['dur'] for k in ks))
            if len(oth) >= 2: (SC if se == 'SC' else VS).append(a['dur'] + z['dur'] - np.median(oth))
    o.update(pg=G, psc=SC, pvs=VS, lane=lane)
    # VSC gap factor pairs
    x, yv = [], []; tr = X['status']
    for j, (t, s) in enumerate(tr):
        if s != 'VSC' or j + 1 >= len(tr): continue
        e = tr[j + 1][0]; pitted = {p['d'] for p in X['pit'] if p['exit'] > t - 30 and p['entry'] < e + 30}
        if min(X['DN'], key=lambda k: M.asof(X['_pos'][k], t, 99)) in pitted: continue
        for d in X['DN']:
            u, v = M.gap_raw(X, d, t), M.gap_raw(X, d, e)
            if d not in pitted and u and v and 0 < u < 40 and v < 60: x.append(u); yv.append(v)
    lb = laps_by(X); ld = np.sort(list(X['_ld'].values())); ep = lambda q: [int(((ld > t) & (ld <= tr[j + 1][0])).sum()) for j, (t, s) in enumerate(tr) if s == q and j + 1 < len(tr)]
    o.update(vx=x, vy=yv, nst={s: sum(q == s for _, q in tr) for s in ('SC', 'VSC', 'RED')}, sclen=ep('SC'), vsclen=ep('VSC'))
    last = {d: max((n for n, e in lb[d]), default=0) for d in X['DN']}; mx = max(last.values()); o['dnf'] = sum(last[d] < mx - 4 for d in X['DN']); o['ll'] = len(X['laps']); ch = []
    for d in X['DN']:
        e = X['_le'].get((d, 1))
        if e: ch.append(M.asof(X['_pos'][d], e + 2, np.nan) - X['gpos'][X['IX'][d]])
    o['start'] = [c for c in ch if not np.isnan(c)]
    # stop-model rows: green (y, owed, age, rem, comp) per car-lap; neutral (.., vsc) per car-episode
    g_, ne = [], []; PN = {(p['d'], p['n']): p for p in X['pit']}; NL = X['NL']
    for d in X['DN']:
        S = sorted((s for s in X['stints'] if s['d'] == d), key=lambda s: s['ls'])
        if not S or S[0]['ls'] != 1: continue
        LD = [l for l in X['laps'] if l['d'] == d and 2 <= l['n'] < NL]
        for l in LD:
            if l['e'] >= NINE or any(l['s'] < e and l['e'] > s for s, e in ng): continue
            V = [s for s in S if s['ls'] <= l['n']]; cur = V[-1]
            g_.append((float((d, l['n']) in PN and PN[d, l['n']]['lane'] < 60), len({s['c'] for s in V}) < 2, cur['a0'] + l['n'] - cur['ls'], NL - l['n'], COMPS.index(cur['c'])))
        for j, (t, s) in enumerate(tr):
            if s not in ('SC', 'VSC'): continue
            e = tr[j + 1][0] if j + 1 < len(tr) else NINE; L = [l for l in LD if l['s'] <= t < l['e']]
            if not L or any(p['d'] == d and p['entry'] < t < p['exit'] for p in X['pit']): continue
            n = L[0]['n']; V = [q for q in S if q['ls'] <= n]; cur = V[-1]
            ne.append((float(any(p['d'] == d and t < p['entry'] <= e and p['lane'] < 60 for p in X['pit'])), len({q['c'] for q in V}) < 2, cur['a0'] + n - cur['ls'], NL - n, COMPS.index(cur['c']), s == 'VSC'))
    o['gr'] = np.array(g_, float).reshape(-1, 5); o['ne'] = np.array(ne, float).reshape(-1, 6); Q.awrite(f, o); return o


# ------------------------------------------------------------------ fit
PR0 = np.array([.06, .05, .035, -.4, .3, -.05]); SD0 = np.array([.05, .05, .05, .4, .4, .05])


def hier(S):
    """empirical-Bayes race effects beta_r ~ N(mu, diag tau^2); noise sd = block-sum sd of the race"""
    S = [s for s in S if s['n'] > 100 and np.isfinite(s['sig'])]; mu, t2 = PR0.copy(), SD0 ** 2
    for _ in range(60):
        E, V = [], []
        for s in S:
            v = s['sig'] ** 2; C = np.linalg.inv(s['XtX'] / v + np.diag(1 / t2)); E.append(C @ (s['Xty'] / v + mu / t2)); V.append(np.diag(C))
        E, V = np.array(E), np.array(V); mu = (E.sum(0) + PR0 * .5) / (len(S) + .5); t2 = np.maximum(((E - mu) ** 2 + V).mean(0), 1e-6)
    m = mu[:3].copy()   # ordering SOFT >= MEDIUM >= HARD >= .01
    if m[0] < m[1]: m[:2] = m[:2].mean()
    if m[1] < m[2]: m[1:] = m[1:].mean()
    if m[0] < m[1]: m[:] = m.mean()
    mu[:3] = np.maximum(m, .01); return mu, np.sqrt(t2), {s['code']: e for s, e in zip(S, E)}


def fit(S26, SH):
    """S26: stats of 2026 training races; SH: stats of 2023-25 dry races. Pace, noise, pit loss, hazards from S26 (if >= 8 races); wear, stop behaviour, SC length pooled."""
    from sklearn.linear_model import LogisticRegression
    th = {}; al = list(S26) + list(SH); P = S26 if len(S26) >= 8 else al; mu, sd, E = hier(al); th['mu'], th['sd_b'] = mu, sd
    th['sig_e'] = float(np.sqrt(np.nanmedian([s['sig'] ** 2 for s in P]))); th['rsd'] = float(np.mean([s['rsd'] for s in P])); xs, ys = [], []
    for s in P:
        if not s['qok'] or s['code'] not in E: continue
        ok = s['cnt'] >= 8; fe = s['yb'] - s['Xb'] @ E[s['code']]; q = s['qgap'][ok]; xs += list(q - q.mean()); ys += list(fe[ok] - fe[ok].mean())
    xs, ys = np.array(xs), np.array(ys); th['beta_q'] = float(xs @ ys / (xs @ xs)); th['tau_d'] = float(1.4826 * np.median(np.abs(ys - th['beta_q'] * xs)))
    dv = [(s['fp'][c][0] - (E[s['code']][j] + E[s['code']][5])) ** 2 - s['fp'][c][1] ** 2 for s in S26 if s['code'] in E for j, c in enumerate(COMPS) if c in s['fp']]
    th['tau_fp'] = float(np.sqrt(max(np.mean(dv), .03 ** 2))) if dv else .1
    cat = lambda k, Z: np.concatenate([np.asarray(s[k], float) for s in Z]) if Z else np.zeros(0)
    th['pit_green'] = float(np.median(cat('pg', P))); th['lane'] = float(np.median(cat('lane', P)))
    for k, n in (('psc', 'pit_sc'), ('pvs', 'pit_vsc')):
        v = cat(k, P); v = v if len(v) >= 15 else cat(k, al); th[n] = float(np.clip(np.median(v), 4, th['pit_green'])) if len(v) >= 5 else .5 * th['pit_green']; th['n_' + n] = len(v)
    x, y = cat('vx', al), cat('vy', al); th['vsc_factor'] = float(np.clip(x @ y / (x @ x), .3, 1)) if len(x) >= 5 else 1.; LT = sum(s['NL'] for s in P)
    for k, n in (('h_sc', 'SC'), ('h_vsc', 'VSC'), ('h_red', 'RED')): th[k] = (sum(s['nst'][n] for s in P) + .5) / (LT + 1)
    th['h_dnf'] = (sum(s['dnf'] for s in P) + .5) / sum(s['ll'] for s in P); th['sd_start'] = float(np.std(cat('start', P)))
    th['sc_mean'] = float(np.mean(cat('sclen', al))); th['vsc_mean'] = float(max(1, np.mean(cat('vsclen', al))))
    for k, n in (('gr', 'h_g'), ('ne', 'h_n')):   # empirical stop model, race posterior wear as covariate
        Xf, yf = [], []
        for s in al:
            r = s[k]
            if not len(r): continue
            b = E.get(s['code'], mu); wear = np.maximum(b[:3], .005)[r[:, 4].astype(int)] * r[:, 2]
            Xf.append(np.column_stack(hfeat(r[:, 1], r[:, 2], r[:, 3], s['NL'], r[:, 4], wear, r[:, 5] if k == 'ne' else 0.))); yf.append(r[:, 0])
        Xf, yf = np.vstack(Xf), np.concatenate(yf); m, sc = Xf.mean(0), Xf.std(0) + 1e-9
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); lr = LogisticRegression(C=1., max_iter=500).fit((Xf - m) / sc, yf)
        th[n] = (float(lr.intercept_[0] - (m / sc) @ lr.coef_[0]), lr.coef_[0] / sc); th['n' + n] = (len(yf), float(yf.mean()))
    th['race_b'] = {c: e.round(3).tolist() for c, e in E.items()}; return th


# ------------------------------------------------------------------ state
def state(X, T, th, minute=True, hyp=HYP):
    D = len(X['DN']); IX = X['IX']; NL = X['NL']; stat = M.stat_at(X, T); lb = laps_by(X); qb = X['qbest']; red = stat == 'RED'
    done = {d: max([n for n, e in lb[d] if e <= T], default=0) for d in X['DN']}; lastx = {d: max([e for n, e in lb[d] if e <= T], default=X['T0']) for d in X['DN']}; t = min(max(done.values()), NL)
    pits = [p for p in X['pit'] if p['exit'] <= T]; inpit = {p['d'] for p in X['pit'] if p['entry'] <= T < p['exit']}; ex = {(p['d'], p['n'] + 1) for p in pits}
    st0 = min([l['s'] for l in X['laps'] if l['n'] == t + 1 and l['s'] <= T], default=None)   # start of the leader's current lap
    if st0 is None: st0 = min([e for d in X['DN'] for n, e in lb[d] if n == t and e <= T], default=T) if t else X['T0']
    R = lap_rows(X, T); base = np.median([r[4] for r in R[-60:]]) if minute and len(R) >= 20 else 1.05 * qb
    ref = base if stat == 'GREEN' else (1.45 if stat == 'SC' else 1.3) * base if minute else 1.5 * qb
    frac = 0. if red else float(np.clip((T - st0) / ref, 0, .95))
    run = np.ones(D, bool); pos = np.full(D, 99.); gap = np.full(D, np.nan); comp = np.full(D, -1); age = np.zeros(D); owed = np.ones(D, bool); pend = np.zeros(D); tiv = np.zeros(D)
    j = np.searchsorted(X['_ivt'], T, 'right'); glast = X['_ivt'][j - 1] if j else 0; redT = [a for a, s in X['status'] if s == 'RED' and a <= T]
    V = {d: visible_stints(X, d, done[d], ex) for d in X['DN']}; newc = [s[-1]['c'] for d, s in V.items() if len(s) > 1 and s[-1]['ls'] > t - 12]; rem = NL - t

    def infer(cur, ow):
        """most likely new compound: a car owing a stop must change; what other cars have just taken; HARD if long, MEDIUM/SOFT if short"""
        sc = {c: newc.count(c) for c in COMPS}; sc['HARD' if rem > .30 * NL else ('MEDIUM' if rem > .15 * NL else 'SOFT')] += 2; sc['HARD'] += .2; sc['MEDIUM'] += .1
        return COMPS.index(max((c for c in COMPS if not (ow and c == cur)), key=lambda c: sc[c]))
    ref0 = min(glast, redT[-1] + 1.5 * qb) if red and redT else glast
    for d in X['DN']:
        i = IX[d]; k = np.searchsorted(X['_iv'][d][0], T, 'right'); last = X['_iv'][d][0][k - 1] if k else 0; tiv[i] = last
        g = M.asof(X['_iv'][d], T, None); pos[i] = M.asof(X['_pos'][d], T, X['gpos'][i])
        out = T > X['T0'] + 90 and last < ref0 - (2.5 * qb if pos[i] == 1 or g == 0 else 75)
        if minute and out and not red: out = T - lastx[d] > ref * (1.35 if stat == 'GREEN' else 1.8) + (40 if d in inpit else 0)   # a live car's feed can stop for minutes: out only if its lap is overdue too
        if red: out = (T > X['T0'] + 90 and last < redT[-1] - 75 and (not minute or lastx[d] < redT[-1] - 1.6 * qb)) or (T > redT[-1] + 300 and not any(q['d'] == d and redT[-1] - 60 <= q['entry'] <= T for q in X['pit']))
        run[i] = not out; S = V[d]
        if S: comp[i] = COMPS.index(S[-1]['c']); age[i] = S[-1]['a0'] + max(0, done[d] + 1 - S[-1]['ls'])
        owed[i] = len({s['c'] for s in S}) < 2
        lp = [p for p in X['pit'] if p['d'] == d and p['entry'] <= T and p['n'] > 1 and (p['exit'] > T or p['lane'] < 60)]
        if lp and S and not red:
            p = max(lp, key=lambda q: q['entry']); q_in = T < p['exit']
            if q_in or S[-1]['ls'] <= p['n']:    # fix 1: tyres changed, the new stint row is not visible yet
                comp[i] = infer(S[-1]['c'], owed[i]); age[i] = 0 if q_in else max(0, done[d] - p['n']); owed[i] = False
            if q_in:                             # fix 2: loss of the status at pit entry, part still to be paid
                cost = dict(SC=th['pit_sc'], VSC=th['pit_vsc']).get(M.stat_at(X, p['entry']), th['pit_green']); tt = max(min(T, last), p['entry']) if minute else T
                pend[i] = cost * np.clip(1 - (tt - p['entry']) / (th['lane'] + 2.), 0, 1)
        if g is not None and T > X['T0']: gap[i] = 1.03 * qb * int(g[1:].split()[0]) if isinstance(g, str) else g
    lead = int(np.argmin(np.where(run, pos, 999)))
    if minute and T > X['T0'] + 90 and not red:
        for d in X['DN']:
            i = IX[d]
            if i == lead or not run[i] or isinstance(M.asof(X['_iv'][d], T, None), str): continue
            if done[d] and lastx[d] > tiv[i] + 5: gap[i] = max(0., lastx[d] - X['_ld'][done[d]])     # last line crossing is newer than the stale feed
            elif gap[i] == 0 and pos[i] > 1:                                                         # stale zero of a former leader
                o = [gap[k] for k in range(D) if run[k] and pos[k] < pos[i] and np.isfinite(gap[k]) and k != lead]; gap[i] = (max(o) if o else 0) + .5
            if t - done[d] >= 2: gap[i] = max(gap[i] if np.isfinite(gap[i]) else 0, 1.03 * qb * (t - done[d] - 1))
    for i in range(D):
        if np.isnan(gap[i]): gap[i] = .5 * (pos[i] - 1)
    gap[lead] = 0.
    # ---- joint Bayesian pace/wear regression: base + beta_q qgap + u_i + race features; priors from the training fit, FP2 down-weighted by tau_fp
    mu, sd = th['mu'], th['sd_b']; P0 = np.diag(1 / sd ** 2); h0 = mu / sd ** 2
    for j_, c in enumerate(COMPS):
        if c in X['fp']['net']:
            v = np.zeros(K); v[j_] = 1; v[5] = 1; s2 = X['fp']['net'][c][1] ** 2 + th['tau_fp'] ** 2; P0 = P0 + np.outer(v, v) / s2; h0 = h0 + v * X['fp']['net'][c][0] / s2
    nq = 1 + D + K; H = np.zeros((nq, nq)); h = np.zeros(nq); H[0, 0] = 1e-8; H[np.arange(1, D + 1), np.arange(1, D + 1)] = 1 / th['tau_d'] ** 2; H[D + 1:, D + 1:] = P0; h[D + 1:] = h0; pr = th['beta_q'] * X['qgap']; n = len(R)
    if n:
        B = np.zeros((n, nq)); B[:, 0] = 1; r_ = np.array([z[:5] for z in R], float); ii = r_[:, 0].astype(int); B[np.arange(n), 1 + ii] = 1; B[:, D + 1:] = [feats(z[1], z[2], z[3]) for z in R]
        w = np.where([z[5] for z in R], hyp['tw'], 1.) * .5 ** ((t - r_[:, 3]) / hyp['hl']) / th['sig_e'] ** 2; H += (B * w[:, None]).T @ B; h += B.T @ (w * (r_[:, 4] - pr[ii]))
    H[0, 0] += 1e-6; sc_ = 1 / np.sqrt(np.diag(H)); C = np.linalg.inv(H * np.outer(sc_, sc_)) * np.outer(sc_, sc_); m = C @ h; C1 = (C[1:, 1:] + C[1:, 1:].T) / 2; ch = np.linalg.cholesky(C1 + 1e-9 * np.eye(nq - 1))
    el = T - [a for a, s in X['status'] if a <= T][-1]
    return dict(T=T, lap=t, frac=frac, stat=stat, run=run, pos=pos, gap=gap + pend, comp=comp, age=age, owed=owed, u=m[1:D + 1] + pr, bet=m[D + 1:], ch=ch, NL=NL, fresh=bool(T < X['T0'] + 5), el=float(min(el / (1.5 * qb), 9)), n=n, opp=bool(T - el >= st0))


# ------------------------------------------------------------------ simulation
_Z = {}


def draws(D, N, n=84):
    if (D, N) not in _Z:
        g = np.random.default_rng(SEED); f = 'f4'
        if len(_Z) > 4: _Z.clear()
        _Z[D, N] = dict(p=g.standard_normal((N, 40)), e=g.standard_normal((n, N, D)).astype(f), u=g.random((n, N)), d=g.random((n, N, D)).astype(f), s=g.random((N, D)).astype(f), st=g.random((n, N, D)).astype(f), r=g.standard_normal((N, D)).astype(f), x=g.random((n, N)).astype(f))
    return _Z[D, N]


def sort_cars(order, c, thr, free=None, adv=None, need=None):
    """odd-even version of the v2 bubble sort: a follower goes ahead when it is more than thr in front (any gain if the car ahead is 'free')"""
    D = c.shape[1]; same = k = 0; Z = [q for q in (c, order, free, adv, need) if q is not None]
    while same < 2 and k < 2 * D:
        a = k % 2; l_, r_ = slice(a, D - 1, 2), slice(a + 1, D, 2); m = c[:, r_] < c[:, l_] - (thr if free is None else np.where(free[:, l_], 0, thr)) if adv is None else (c[:, r_] < c[:, l_]) & (free[:, l_] | (adv[:, l_] - adv[:, r_] > need[:, r_]))
        if m.any():
            same = 0
            for q in Z:
                x = q[:, l_].copy(); y = q[:, r_].copy(); q[:, l_] = np.where(m, y, x); q[:, r_] = np.where(m, x, y)
        else: same += 1
        k += 1
    return order, c


def initial(s, N):
    D = len(s['run']); run = s['run']; cum = np.where(run, s['gap'], 1e6)[None].repeat(N, 0).astype('f4')
    o = np.argsort(np.where(run, s['pos'], 900 + np.arange(D)), kind='stable')[None].copy(); c = np.take_along_axis(cum[:1], o, 1); o, c = sort_cars(o, c, M.PASS); return cum, o.repeat(N, 0)


def compact(sim):
    """drop retired cars and cars two or more laps down before simulating; order comes back for all cars"""
    def f(s, th, *a, **k):
        D = len(s['run']); lim = 2.5 * np.median(s['gap'][s['run']]) + 200 if s['run'].any() else 0; ix = np.where(s['run'] & (s['gap'] < lim))[0]
        if len(ix) < 2 or len(ix) == D: return sim(s, th, *a, **k)
        t = dict(s); [t.__setitem__(q, s[q][ix]) for q in ('run', 'pos', 'gap', 'comp', 'age', 'owed', 'u')]; t['ch'] = s['ch'][np.r_[ix, D:D + K]]
        p, o = sim(t, th, *a, **k); N = len(o); P = np.zeros(D); P[ix] = p; rest = np.setdiff1d(np.arange(D), ix); P = P * (1 - .5 * len(rest) / (N + .5 * D)); P[rest] = .5 / (N + .5 * D)
        return P / P.sum(), np.hstack([ix[o], np.repeat(rest[None], N, 0)])
    return f


def prob(first, D, N): return (np.bincount(first, minlength=D) + .5) / (N + .5 * D)


def alt_comp(comp, rem, NL, owed):
    """new tyre: HARD for long, MEDIUM for medium, SOFT for short remaining distance; a car owing a stop must change compound"""
    t = 2 if rem > .35 * NL else (1 if rem > .15 * NL else 0); return np.where(owed & (comp == t), 2 if t == 1 else 1, t)


class Sim:
    """common initialisation"""
    def __init__(q, s, th, N, psdm=1., rst=1.):
        D = len(s['run']); q.Z = Z = draws(D, N); z = (Z['p'][:, :s['ch'].shape[1]] @ s['ch'].T).astype('f4'); q.rw = np.arange(N)[:, None]; q.cum, q.order = initial(s, N); q.th = th; q.rst = rst
        p = s['u'].astype('f4') + psdm * z[:, :D]; q.p = p - p.min(1, keepdims=True); bet = s['bet'].astype('f4') + z[:, D:D + K]; q.sl = np.maximum(bet[:, :3], .005); q.off = np.stack([bet[:, 3], 0 * bet[:, 3], bet[:, 4]], 1)
        q.age = s['age'][None].repeat(N, 0).astype('f4'); q.comp = np.where(s['comp'] < 0, 1, s['comp'])[None].repeat(N, 0).copy(); q.owed = s['owed'][None].repeat(N, 0).copy()
        if s['stat'] == 'RED':
            q.grid(np.ones(N, bool)); q.tyres(np.ones((N, 1), bool), s['NL'] - s['lap'], s['NL'])
        elif s['fresh']: q.grid(np.ones(N, bool))

    def pick(q, v): return v[q.rw, q.comp]

    def grid(q, mask):  # standing start: current order plus fitted start-position noise
        rk = np.argsort(q.order, 1).astype(float); al = q.cum < 1e5; o2 = np.argsort(np.where(al, rk + q.th['sd_start'] * q.rst * q.Z['r'], 900 + rk), 1, kind='stable'); r2 = np.argsort(o2, 1)
        q.order = np.where(mask[:, None], o2, q.order); q.cum = np.where(mask[:, None] & al, .25 * r2, q.cum)

    def tyres(q, m, left, NL):
        q.comp = np.where(m & q.owed, alt_comp(q.comp, left, NL, q.owed), q.comp); q.age = np.where(m, 0., q.age); q.owed = q.owed & ~m


@compact
def sim_a(s, th, N=3000):
    """v2 engine (threshold passing) with fixes 1-3"""
    D = len(s['run']); NL = s['NL']; lap = s['lap']; rem = NL - lap
    if rem == 0: cum, order = initial(s, N); return prob(order[:, 0], D, N), order
    q = Sim(s, th, N); Z = q.Z; stoplap = lap + 1 + np.floor(Z['s'] * rem).astype(int); hs, hv, hr = th['h_sc'], th['h_vsc'], th['h_red']; w = 1 - s['frac']
    for L in range(lap + 1, NL + 1):
        u = Z['u'][L]; f = w if L == lap + 1 else 1.; left = NL - L
        sc = u < hs * f; vsc = (u >= hs * f) & (u < (hs + hv) * f); red = (u >= (hs + hv) * f) & (u < (hs + hv + hr) * f)
        if L == lap + 1 and s['stat'] in ('SC', 'VSC'): sc = np.full(N, s['stat'] == 'SC'); vsc = ~sc; red = np.zeros(N, bool)
        neu = sc | vsc; s_l = q.pick(q.sl); of = q.pick(q.off); cum = q.cum + f * (q.p + s_l * q.age + of) + np.sqrt(f) * th['sig_e'] * Z['e'][L]; q.age = q.age + 1
        cum = np.where((cum > 1e5) | (Z['d'][L] < th['h_dnf'] * f), 1e6, cum); alive = cum < 1e5
        if vsc.any(): ld = cum.min(1)[:, None]; cum = np.where(vsc[:, None] & alive, ld + (cum - ld) * th['vsc_factor'], cum)
        q.cum = cum
        if red.any(): q.grid(red); q.tyres(red[:, None], left, NL)
        # rational stop: gain of fresh tyres over the remaining laps against the fitted loss under the current status
        nc = alt_comp(q.comp, left, NL, q.owed); sn = q.sl[q.rw, nc]; gain = left * (s_l * q.age + of - q.off[q.rw, nc]) + (s_l - sn) * left ** 2 / 2
        cost = np.where(sc, th['pit_sc'], np.where(vsc, th['pit_vsc'], th['pit_green']))[:, None]; pays = (gain > cost) & (neu[:, None] | (Z['st'][L] < M.HSTOP))
        stop = alive & ~red[:, None] & (left > 0) & ((q.owed & ((stoplap == L) | neu[:, None] | (left == 1))) | pays)
        if stop.any(): q.cum = q.cum + np.where(stop, cost, 0); q.comp = np.where(stop, nc, q.comp); q.age = np.where(stop, 0, q.age); q.owed = q.owed & ~stop
        c = np.take_along_axis(q.cum, q.order, 1); q.order, c = sort_cars(q.order.copy(), c, M.PASS)
        if sc.any():   # bunch after the stops (fix 2): a stop under SC is measured against the real gaps
            rk = np.argsort(q.order, 1); ld = q.cum.min(1)[:, None]; q.cum = np.where(sc[:, None] & alive, ld + 1. * rk, q.cum)
    return prob(q.order[:, 0], D, N), q.order


def haz(b, ow, ag, left, NL, cm, wear, v=0.):
    x = b[0]
    for k, z in enumerate(hfeat(ow, ag, np.full_like(ag, left), NL, cm, wear, v)): x = x + b[1][k] * z
    return 1 / (1 + np.exp(-np.clip(x, -20, 20)))


@compact
def sim_b(s, th, hyp=HYP, N=2000):
    """A3: cars held up behind slower cars, SC lasting several laps, empirical stop hazards with race wear as covariate"""
    D = len(s['run']); NL = s['NL']; lap = s['lap']; rem = NL - lap
    if rem == 0: cum, order = initial(s, N); return prob(order[:, 0], D, N), order
    q = Sim(s, th, N, hyp['psdm']); Z = q.Z; sig = th['sig_e'] * hyp['sigm']; hs, hv, hr = th['h_sc'], th['h_vsc'], th['h_red']; w = 1 - s['frac']
    inSC = np.full(N, s['stat'] == 'SC'); inV = np.full(N, s['stat'] == 'VSC'); pe = 1 / max(1., th['sc_mean']); pv = 1 / max(1., th['vsc_mean']); late = 1. if s['opp'] and hyp['lt'] else np.exp(-1.5 * s['el'])   # neutralised within the leader's current lap: nobody in front has passed the pit entry yet
    for L in range(lap + 1, NL + 1):
        first = L == lap + 1; u = Z['u'][L]; f = w if first else 1.; left = NL - L; new = ~(inSC | inV) & (u < (hs + hv + hr) * f)
        nsc = new & (u < hs * f); nvs = new & ~nsc & (u < (hs + hv) * f); red = new & ~nsc & ~nvs; sc = inSC | nsc; vsc = inV | nvs; neu = (sc | vsc)[:, None]; go = np.where(sc, 0., np.where(vsc, .3, 1.))[:, None]
        wear = q.pick(q.sl) * q.age; adv = q.p + wear + q.pick(q.off); cum = q.cum + f * go * adv + np.sqrt(f * go) * sig * Z['e'][L]; q.age = q.age + np.where(sc, .5, 1.)[:, None]
        cum = np.where((cum > 1e5) | (Z['d'][L] < th['h_dnf'] * f * np.where(neu, .3, 1)), 1e6, cum); alive = cum < 1e5; ent = nsc | nvs
        if (nvs | (vsc & first)).any(): ld = cum.min(1)[:, None]; cum = np.where((nvs | (vsc & first))[:, None] & alive, ld + (cum - ld) * th['vsc_factor'], cum)
        q.cum = cum
        if red.any(): q.grid(red); q.tyres(red[:, None], left, NL)
        stop = np.zeros((N, D), bool)
        if left > 0:
            hz = haz(th['h_g'], q.owed, q.age, left, NL, q.comp, wear) * f; hz = np.where(q.owed & (left == 1), 1., hz)
            if neu.any():
                hn = haz(th['h_n'], q.owed, q.age, left, NL, q.comp, wear, vsc[:, None] * 1.) * np.where(ent, 1., late)[:, None]
                hz = np.where(neu, np.where((ent | first)[:, None], hn, np.where(q.owed & (left == 1), 1., .02)), hz)
            stop = alive & ~red[:, None] & (Z['st'][L] < hz); cost = np.where(sc, th['pit_sc'], np.where(vsc, th['pit_vsc'], th['pit_green']))[:, None]
            q.cum = q.cum + np.where(stop, cost, 0); q.comp = np.where(stop, alt_comp(q.comp, left, NL, q.owed), q.comp); q.age = np.where(stop, 0, q.age); q.owed = q.owed & ~stop
        # order: free past cars that stopped or retired; otherwise the follower must gain pas s on the car ahead within the lap, or it is held at its bumper
        o = q.order.copy(); c = np.take_along_axis(q.cum, o, 1); free = np.take_along_axis(stop | ~alive, o, 1) | neu; 
        if hyp['pm']:   # a held-up car passes with probability logistic((expected pace advantage - pas) / ps) per lap
            un = np.clip(Z['st'][L][:, ::-1], 1e-6, 1 - 1e-6); sort_cars(o, c, 0, free, np.take_along_axis(adv, o, 1), hyp['pas'] + hyp['ps'] * np.log(un / (1 - un)))
        else: sort_cars(o, c, hyp['pas'], free)
        for i in range(1, D): c[:, i] = np.where(c[:, i] < 1e5, np.maximum(c[:, i], c[:, i - 1] + hyp['stick']), c[:, i])
        if sc.any(): c = np.where(sc[:, None] & (c < 1e5), c[:, :1] + hyp['scgap'] * np.arange(D), c)
        np.put_along_axis(q.cum, o, c, 1); q.order = o; x = Z['x'][L]; inSC = sc & ~((x < pe) & ~nsc); inV = vsc & ~(x < pv)
    return prob(q.order[:, 0], D, N), q.order


# ------------------------------------------------------------------ 2023-25 races
SCHED = {'Montreal': 70, 'Spielberg': 71, 'Silverstone': 52, 'Singapore': 62, 'Suzuka': 53, 'Lusail': 57, 'Mexico City': 71, 'Las Vegas': 50, 'Yas Marina Circuit': 58, 'Jeddah': 50, 'Melbourne': 58, 'Miami': 57, 'Monte Carlo': 78}


def hist_ids():
    import hist
    return [z['id'] for z in hist.list_races() if z.get('ok') and z['wet'] <= .05 and z.get('nodry', 0) <= .05 and np.isfinite(hist.loadX(z['id'])['T0'])]


def hist_X(i):
    import hist
    X = hist.loadX(i); X['NL'] = min(X['NL'], SCHED.get(X['meta']['circuit'], 99)); X['laps'] = [l for l in X['laps'] if l['n'] <= X['NL'] and l['s'] <= l['e']]; return X   # round2: drop laps whose recorded start is after their end (1 corrupt record found by the truncation test, 2023 Mexico)


def hist_stats(): return [race_stats(hist_X(i)) for i in hist_ids()]
