"""Per-race structural estimates (extract) and empirical-Bayes / partial pooling by circuit key and season. No winner labels anywhere."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
import sys, pickle, math; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / 'core'))
import numpy as np, panel as Q, hist as H
from scipy.special import gammaln, betaln
M = Q.M; FC = HERE / 'cache'; FC.mkdir(exist_ok=True); GAP = 1.5   # 'stuck' = within 1.5 s of the car directly ahead at the line


BAD = {'2023_Interlagos_9205': 'status stuck at RED (no restart message), 0 green laps', '2025_Miami_10033': 'laps 1-24 missing, T0 = NaN'}


def hist_ids():
    """2023-25 dry races with complete data (same 5% wet rule), minus two corrupt feeds"""
    return [z['id'] for z in H.list_races() if z.get('ok') and z['wet'] <= .05 and z['id'] not in BAD]


_NL = {}


def hist_NL(ck):
    """scheduled distance = smallest yearly maximum (some feeds contain the cool-down lap)"""
    if not _NL:
        for z in H.list_races():
            if z.get('ok') and z['wet'] <= .05 and z['id'] not in BAD: _NL[z['ck']] = min(_NL.get(z['ck'], 999), z['maxlap'])
    return _NL[ck]


def extract(id_):
    f = FC / f'ext_{str(id_).replace(" ", "_")}.pkl'
    if f.exists(): return pickle.loads(f.read_bytes())
    if id_ in Q.ORDER: X = Q.loadX(id_); meta = dict(ck=Q.WK[id_]['Race']['ck'], year=2026, circuit=Q.WK[id_]['Race']['circuit'])
    else: X = H.loadX(id_); X['NL'] = hist_NL(X['meta']['ck']); meta = {k: X['meta'][k] for k in ('ck', 'year', 'circuit')}
    o = dict(id=id_, **meta); D = len(X['DN']); leadmax = min(X['NL'], max(l['n'] for l in X['laps'])); o['laps'] = leadmax; F = M.green_laps(X)
    # ---- pace fit: driver FE + net_c * age - fuel * (n - age): net_c is identified within stints
    A = np.zeros((len(F), D + 4)); y = np.array([z[4] for z in F])
    for k, (i, c, a, n, v, _) in enumerate(F): A[k, i] = 1; A[k, D + c] = a; A[k, D + 3] = -(n - a)
    R = np.vstack([A, 1e-6 * np.eye(D + 4)]); b = np.linalg.lstsq(R, np.r_[y, np.zeros(D + 4)], rcond=None)[0]; rs = y - A @ b
    keep = np.abs(rs) < 3 * 1.4826 * np.median(np.abs(rs)) + .3   # robust refit (traffic, mistakes)
    R = np.vstack([A[keep], 1e-6 * np.eye(D + 4)]); b = np.linalg.lstsq(R, np.r_[y[keep], np.zeros(D + 4)], rcond=None)[0]; rs = y[keep] - A[keep] @ b
    s2 = rs @ rs / max(1, keep.sum() - D - 4); C = s2 * np.linalg.pinv(R.T @ R); o['rsd'] = float(np.sqrt(s2)); cc = np.array([z[1] for z in F])[keep]
    o['net'] = {c: (float(b[D + c]), 1.5 * float(np.sqrt(C[D + c, D + c]))) for c in range(3) if (cc == c).sum() >= 40}  # 1.5: autocorrelation
    fok = np.bincount([z[0] for z in F], minlength=D) >= 5

    def pred(d, n):
        s = M.stint_of(X, d, n); i = X['IX'][d]
        if s is None or not fok[i]: return None
        a = s['a0'] + n - s['ls']; return b[i] + b[D + M.COMPS.index(s['c'])] * a - b[D + 3] * (n - a)
    # ---- pit loss, green and SC/VSC (same definitions as inrace_mc.fit)
    LP = {(l['d'], l['n']): l for l in X['laps']}; pl = {(p['d'], p['n'] + j) for p in X['pit'] for j in (0, 1)}; ng = M.nongreen(X, M.NINE); gl, nl = [], []
    for p in X['pit']:
        a, z = LP.get((p['d'], p['n'])), LP.get((p['d'], p['n'] + 1))
        if p['lane'] > 60 or p['n'] <= 1 or not a or not z or not a['dur'] or not z['dur'] or z['e'] >= M.NINE: continue
        if not any(a['s'] < e and z['e'] > s for s, e in ng):
            e1, e2 = pred(p['d'], p['n']), pred(p['d'], p['n'] + 1)
            if e1 is not None and e2 is not None and (a['dur'] + z['dur'] - e1 - e2) < 60: gl.append(a['dur'] + z['dur'] - e1 - e2)
        elif M.stat_at(X, p['entry']) in ('SC', 'VSC'):
            oth = []
            for d in X['DN']:
                ks = [(d, p['n']), (d, p['n'] + 1)]
                if all(k in LP and LP[k]['dur'] and k not in pl for k in ks) and abs(LP[ks[0]]['s'] - a['s']) < 30: oth.append(sum(LP[k]['dur'] for k in ks))
            if len(oth) >= 2: nl.append(a['dur'] + z['dur'] - np.median(oth))
    md = lambda v, fl: (float(np.median(v)), float(max(fl, 1.253 * 1.4826 * np.median(np.abs(np.array(v) - np.median(v)))) / math.sqrt(len(v)))) if len(v) >= 3 else None
    o['pit'] = md(gl, 1.); o['neu'] = md(nl, 4.); o['n_pit'] = len(gl); o['n_neu'] = len(nl)
    for s in ('SC', 'VSC', 'RED'): o[s] = sum(q == s for _, q in X['status'])
    last = {d: max((l['n'] for l in X['laps'] if l['d'] == d and l['e'] < M.NINE), default=0) for d in X['DN']}
    o['dnf'] = (int(sum(v < leadmax - 4 for v in last.values())), D)
    # ---- start: places gained or lost on lap 1
    ch = []
    for d in X['DN']:
        g0 = X['gpos'][X['IX'][d]] if d in X['grid'] else M.asof(X['_pos'][d], X['T0'] - 60, np.nan); e = [l['e'] for l in X['laps'] if l['d'] == d and l['n'] == 1 and l['e'] < M.NINE]
        if e: ch.append(M.asof(X['_pos'][d], e[0] + 2, np.nan) - g0)
    ch = np.array(ch, float); ch = ch[~np.isnan(ch)]; o['start'] = (float(np.log(max(.3, np.std(ch)))), 1 / math.sqrt(2 * len(ch))) if len(ch) >= 10 else None
    # ---- overtaking: B directly behind A (same lap) within GAP at the line, green lap, no stops; passed = B ahead at the next line
    ps = []; my = np.median(y)
    for n in range(3, leadmax):
        q = sorted((l['s'], d) for (d, k), l in LP.items() if k == n)
        for (ta, a), (tb, b_) in zip(q, q[1:]):
            g = tb - ta
            if not 0 < g < GAP: continue
            la, lb = LP[(a, n)], LP[(b_, n)]
            if not la['dur'] or not lb['dur'] or any((d, k) in pl for d in (a, b_) for k in (n - 1, n, n + 1)): continue
            ea, eb = la['s'] + la['dur'], lb['s'] + lb['dur']
            if any(la['s'] < e and eb > s for s, e in ng) or max(la['dur'], lb['dur']) > my + 6: continue
            pa, pb = pred(a, n), pred(b_, n)
            if pa is not None and pb is not None: ps.append((pa - pb, g, float(eb < ea)))
    o['pass'] = np.array(ps).reshape(-1, 3); Q.awrite(f, o); return o


# ---------------------------------------------------------------- Normal-Normal
def nn(rows, season, fixed=None):
    """rows: [(ck, season, y, se)]. y = L_season + u_ck + e, u~N(0,tu2), e~N(0,te2+se2). REML grid for (tu, te); season levels free, so 2026 gets its own level."""
    y = np.array([r[2] for r in rows]); v = np.array([r[3] for r in rows]) ** 2; cks = sorted({r[0] for r in rows}); ss = sorted({r[1] for r in rows})
    Zc = np.array([[r[0] == c for c in cks] for r in rows], float); S = np.array([[r[1] == s for s in ss] for r in rows], float); K = Zc @ Zc.T; sd = float(np.std(y)) + 1e-9

    def reml(tu2, te2):
        V = tu2 * K + np.diag(te2 + v); W = np.linalg.inv(V); XtW = S.T @ W; XX = XtW @ S; be = np.linalg.solve(XX, XtW @ y); r = y - S @ be
        return .5 * (np.linalg.slogdet(V)[1] + np.linalg.slogdet(XX)[1] + r @ W @ r), be, W, r
    if fixed is None:
        G = np.r_[0, np.geomspace(.03, 1.5, 14)] * sd; best = min((reml(a * a, e * e + 1e-12)[0], a * a, e * e + 1e-12) for a in G for e in G); tu2, te2 = best[1:]
    else: tu2, te2 = fixed
    _, be, W, r = reml(tu2, te2); u = tu2 * Zc.T @ W @ r; Vu = np.diag(tu2 * np.eye(len(cks)) - tu2 ** 2 * Zc.T @ W @ Zc); lv = dict(zip(ss, be)); L = float(np.mean(be))
    raw = {c: float(np.average((y - S @ be)[Zc[:, j] > 0], weights=1 / (v + te2)[Zc[:, j] > 0])) for j, c in enumerate(cks)}
    return dict(level=float(lv.get(season, L)), levels=lv, u=dict(zip(cks, u)), uv=dict(zip(cks, Vu)), tu2=float(tu2), te2=float(te2), raw=raw)


def nn_pred(f, ck, key='u'): return f['level'] + f[key].get(ck, 0.), f['uv'].get(ck, f['tu2']) + f['te2']


# ---------------------------------------------------------------- Gamma-Poisson (ratio to the season level)
AG = np.geomspace(.3, 1000, 60)


def nb(N, mu, a): return (gammaln(a + N) - gammaln(a) - gammaln(N + 1) + a * np.log(a / (a + mu)) + N * np.log(np.maximum(mu, 1e-12) / (a + mu))).sum()


def gp(rows, season):
    """rows: [(ck, season, count, exposure)]. rate = m * q_season * r_ck, r~Gamma(a,a), q~Gamma(b,b); a, b by marginal ML."""
    ck = np.array([r[0] for r in rows]); ss = np.array([r[1] for r in rows]); n = np.array([r[2] for r in rows], float); e = np.array([r[3] for r in rows], float)
    cks, S = np.unique(ck), np.unique(ss); r = {c: 1. for c in cks}
    for _ in range(4):
        rr = np.array([r[c] for c in ck]); m0 = (n.sum() + .5) / (e * rr).sum(); Ns = np.array([n[ss == s].sum() for s in S]); ms = np.array([(m0 * e * rr)[ss == s].sum() for s in S])
        b = AG[np.argmax([nb(Ns, ms, x) for x in AG])]; qs = dict(zip(S, (b + Ns) / (b + ms))); mu = np.array([m0 * qs[s] for s in ss]) * e
        Nc = np.array([n[ck == c].sum() for c in cks]); mc = np.array([mu[ck == c].sum() for c in cks]); a = AG[np.argmax([nb(Nc, mc, x) for x in AG])]; r = dict(zip(cks, (a + Nc) / (a + mc)))
    return dict(level=float(m0 * qs.get(season, 1.)), r={int(c): float(x) for c, x in r.items()}, raw={int(c): float((x + .5) / (m + .5)) for c, x, m in zip(cks, Nc, mc)}, a=float(a), b=float(b))


# ---------------------------------------------------------------- Beta-Binomial for DNF (per driver start)
def bb(rows, season):
    """rows: [(ck, season, k, n)]. p_ck ~ Beta(a m, a(1-m)); season level shrunk to m the same way; effects added on the logit."""
    ck = np.array([r[0] for r in rows]); ss = np.array([r[1] for r in rows]); k = np.array([r[2] for r in rows], float); n = np.array([r[3] for r in rows], float); m = (k.sum() + .5) / (n.sum() + 1); G = np.geomspace(5, 5000, 60)
    agg = lambda g: (np.unique(g), np.array([k[g == x].sum() for x in np.unique(g)]), np.array([n[g == x].sum() for x in np.unique(g)]))

    def fit(K, T): a = G[np.argmax([(betaln(x * m + K, x * (1 - m) + T - K) - betaln(x * m, x * (1 - m))).sum() for x in G])]; return a, (a * m + K) / (a + T)
    c, K, T = agg(ck); a, p = fit(K, T); s, K2, T2 = agg(ss); b, ps = fit(K2, T2); lg = lambda x: np.log(x / (1 - x)); mm = dict(zip(s, ps)).get(season, m)
    return dict(level=float(mm), off={int(x): float(lg(q) - lg(m)) for x, q in zip(c, p)}, raw={int(x): float(lg((A + .5) / (B + 1)) - lg(m)) for x, A, B in zip(c, K, T)}, a=float(a), b=float(b))


def bb_pred(f, ck, key='off'): l = math.log(f['level'] / (1 - f['level'])) + f[key].get(ck, 0.); return 1 / (1 + math.exp(-l))


# ---------------------------------------------------------------- overtaking: P(pass on a lap) = E[1 - exp(-lam * max(delta - g + eps, 0))], eps ~ N(0, 2 sig_e^2)
_GH = np.polynomial.hermite_e.hermegauss(15)


def pprob(ps, lam, sig):
    adv = (np.clip(ps[:, 0], -3, 3) - ps[:, 1])[:, None] + math.sqrt(2) * sig * _GH[0][None]; return (1 - np.exp(-lam * np.maximum(adv, 0))) @ (_GH[1] / _GH[1].sum())


def lam_ml(ps, sig):
    G = np.geomspace(.003, 10, 80); ll = []
    for g in G: p = np.clip(pprob(ps, g, sig), 1e-9, 1 - 1e-9); ll.append((ps[:, 2] * np.log(p) + (1 - ps[:, 2]) * np.log(1 - p)).sum())
    return float(G[int(np.argmax(ll))])


def pass_fit(E, season, sig):
    """season lam by ML; circuit factors by Gamma-Poisson on (observed passes, passes expected under the season's lam)"""
    Ys = sorted({e['year'] for e in E}); lam = {s: lam_ml(np.vstack([e['pass'] for e in E if e['year'] == s]), sig) for s in Ys}; allm = lam_ml(np.vstack([e['pass'] for e in E]), sig)
    rows = [(e['ck'], e['year'], e['pass'][:, 2].sum(), max(1e-6, pprob(e['pass'], lam[e['year']], sig).sum())) for e in E if len(e['pass'])]
    f = gp(rows, season); return dict(level=lam.get(season, allm), lam=lam, r=f['r'], raw=f['raw'], a=f['a'])


def fit_all(E, season, sig=.8):
    """E: list of extract() dicts (training races only)"""
    f = {k: nn([(e['ck'], e['year'], *e[k]) for e in E if e[k]], season) for k in ('pit', 'neu', 'start')}
    for c in range(3): f[f'net{c}'] = nn([(e['ck'], e['year'], *e['net'][c]) for e in E if c in e['net']], season)
    for s in ('SC', 'VSC', 'RED'): f[s] = gp([(e['ck'], e['year'], e[s], e['laps']) for e in E], season)
    f['dnf'] = bb([(e['ck'], e['year'], *e['dnf']) for e in E], season); f['pass'] = pass_fit(E, season, sig); return f
