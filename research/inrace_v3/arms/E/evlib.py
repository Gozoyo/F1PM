"""Arm E library: neutralisation events, causal event score, pit-loss laws (train + 2023-25), overlays. Structural quantities never use winner labels."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys, hashlib, pickle; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / 'core')); sys.path.insert(0, str(HERE.parent / 'baseline'))
import panel as Q, hist as H, numpy as np
from panel import M
from scipy.optimize import minimize
C = HERE / 'cache'; C.mkdir(exist_ok=True); ST = ['SC', 'VSC', 'RED']; K = 5 * 60; TAU = .5; HL = [5, 10, 20, 40, 1e6]   # minutes
key = lambda s: hashlib.md5('+'.join(sorted(s)).encode()).hexdigest()[:10]


def cached(name, f):
    p = C / name
    if p.exists(): return pickle.loads(p.read_bytes())
    o = f()
    try: Q.awrite(p, o)
    except PermissionError: pass   # another worker holds the file (Windows); recomputing is harmless
    return o


def events(X, end=None):
    """every transition into SC / VSC / RED (a SC that becomes RED is a second, RED, event); clock = race-control message time"""
    if end is None:   # chequered flag message; a few 2023-25 feeds lack it -> last completed lap
        end = ([r['t'] for r in X['rc'] if r['m'].startswith('CHEQUERED')] or [max(l['e'] for l in X['laps'] if l['e'] < M.NINE)])[0]
    out = []; st = X['status']
    for i in range(1, len(st)):
        t, s = st[i]; nx = st[i + 1][0] if i + 1 < len(st) else end
        if s != 'GREEN' and X['T0'] < t < end - 60: out.append(dict(t=t, s=s, prev=st[i - 1][1], end=nx))
    return out


def hist_ok(): return [z['id'] for z in H.list_races() if z['ok'] and z['wet'] <= .05 and z.get('nodry', 0) <= .05]


def ck(X): return X['meta']['ck'] if 'meta' in X else Q.WK[X['code']]['Race']['ck']


def pitobs(X):
    """[(status, loss s)], seconds from pit entry to the line, neutralisation durations; one race, no labels"""
    D = {(l['d'], l['n']): l for l in X['laps']}; pl = {(p['d'], p['n'] + j) for p in X['pit'] for j in (0, 1)}; ng = M.nongreen(X, 9e17)
    gr = {(z[5], z[3]): z[4] for z in M.green_laps(X)}; o = []; fr = []
    for p in X['pit']:
        a, z = D.get((p['d'], p['n'])), D.get((p['d'], p['n'] + 1))
        if p['lane'] > 60 or p['n'] <= 1 or not a or not z or not a['dur'] or not z['dur'] or z['e'] >= M.NINE: continue
        s = M.stat_at(X, p['entry'])
        if not any(a['s'] < e and z['e'] > b for b, e in ng):
            nb = [gr[(p['d'], n)] for n in (p['n'] - 3, p['n'] - 2, p['n'] - 1, p['n'] + 2, p['n'] + 3, p['n'] + 4) if (p['d'], n) in gr]
            if len(nb) >= 3: o.append(('GREEN', a['dur'] + z['dur'] - 2 * np.median(nb))); fr.append(float(np.clip(a['dur'] - (p['entry'] - a['s']), 0, 30)))
        elif s in ('SC', 'VSC'):
            ot = [sum(D[(d, n)]['dur'] for n in (p['n'], p['n'] + 1)) for d in X['DN'] if all((d, n) in D and D[(d, n)]['dur'] and (d, n) not in pl for n in (p['n'], p['n'] + 1)) and abs(D[(d, p['n'])]['s'] - a['s']) < 30]
            if len(ot) >= 2: o.append((s, a['dur'] + z['dur'] - np.median(ot)))
    ev = events(X)
    return dict(code=X['code'], ck=ck(X), obs=o, fr=fr, dur=[(e['s'], e['end'] - e['t']) for e in ev])


def load_any(c): return H.loadX(c) if c[:2] == '20' else Q.loadX(c)


def law(train):
    """pit-loss law from the given 2026 training races plus 2023-25 (circuit green loss shrunk to the global median, one ratio per status)"""
    R = [cached(f'pit_{c.replace(" ", "_")}.pkl', lambda c=c: pitobs(load_any(c))) for c in list(train) + hist_ok()]
    g = np.median([v for r in R for s, v in r['obs'] if s == 'GREEN']); fg = float(np.median([v for r in R for v in r['fr']])); cir, fr = {}, {}
    for k in {r['ck'] for r in R}:
        v = [x for r in R if r['ck'] == k for s, x in r['obs'] if s == 'GREEN']; cir[k] = float((np.median(v) * len(v) + 10 * g) / (len(v) + 10)) if v else float(g)
        f = [x for r in R if r['ck'] == k for x in r['fr']]; fr[k] = float((np.median(f) * len(f) + 5 * fg) / (len(f) + 5)) if f else fg
    ratio = {}; n = {}
    for s in ('SC', 'VSC'):
        v = [x / cir[r['ck']] for r in R for q, x in r['obs'] if q == s]; ratio[s] = float(np.clip(np.median(v), .1, 1)); n[s] = len(v)
    dur = {s: np.sort([d for r in R for q, d in r['dur'] if q == s]) for s in ST}
    return dict(g=float(g), fg=fg, cir=cir, fr=fr, ratio=ratio, n=n, dur=dur, ngreen=sum(s == 'GREEN' for r in R for s, _ in r['obs']))


def score(X, T, s, th, lw):
    """Signed gain per driver (units of one green pit loss) of the neutralisation s that started at T. Uses only information <= T."""
    S = M.state(X, T, th); D = len(X['DN']); k = ck(X); g0 = lw['cir'].get(k, lw['g']); fe = lw['fr'].get(k, lw['fg']); left = max(0, S['NL'] - S['lap']); run = S['run']
    gap = np.clip(S['gap'], 0, 90); gap = np.where(run, gap - gap[run].min(), 200.); lp = {}
    for l in X['laps']:
        if l['s'] <= T and l['s'] >= lp.get(l['d'], -1): lp[l['d']] = l['s']
    lapt = 1.08 * X['qbest']; prog = np.array([np.clip((T - lp[d]) / lapt, 0, 1.2) if d in lp else .5 for d in X['DN']]); slow = 1.35; fe = 1 - (fe + 3) / lapt   # 3 s decision time before pit entry
    passed = prog > fe; tpit = np.where(passed, np.maximum(1 - prog, 0) + fe, fe - prog) * lapt * slow
    if s == 'RED': chance = np.ones(D)
    else: chance = np.mean(lw['dur'][s][:, None] > np.maximum(tpit, 0)[None], 0)
    # future green stop needed: compulsory second compound, or tyre gain over the rest of the race worth .5 to 1.5 x the green loss
    sl = np.maximum(S['slope'][np.maximum(S['comp'], 0)], .02); need = np.where(S['owed'], 1., np.clip(sl * S['age'] * left / g0 - .5, 0, 1))
    if left < 3: need = np.where(S['owed'], need, 0.)
    neu = 0. if s == 'RED' else lw['ratio'][s] * g0; cost = need * chance * neu; rest = need * (1 - chance) * g0
    stop = need * chance * (g0 - neu) / g0   # pure cheap-stop saving
    if s == 'VSC': new = gap + cost + rest
    else:
        rk = np.argsort(np.argsort(np.where(run, gap + cost + S['pos'] * 1e-6, 900 + np.arange(D)))); new = (.25 if s == 'RED' else 1.) * rk + rest
    old = gap + need * g0; g = np.clip((old - new) / g0, -2.5, 2.5); g = np.where(run, g, 0.); stop = np.where(run, stop, 0.)
    return dict(g=g, stop=stop, bunch=g - stop, need=need, chance=chance, passed=passed, prog=prog, gap=gap, owed=S['owed'], age=S['age'], run=run, pos=S['pos'], mean=S['mean'], left=left, lap=S['lap'], NL=S['NL'], g0=g0, neu=neu)


def theta(train): return cached(f'th_{key(train)}.pkl', lambda: M.fit([Q.loadX(x) for x in sorted(train)]))


def race_events(c, others):
    """events of 2026 race c with scores; structural parameters from `others` (c removed)"""
    tr = [x for x in others if x != c]

    def f():
        X = Q.loadX(c); th = theta(tr); lw = law(tr); return [dict(e, sc=score(X, e['t'], e['s'], th, lw)) for e in events(X)]
    return cached(f'ev_{c}_{key(tr)}.pkl', f)


def hist_events(train):
    """2023-25 events scored with the fold's structural parameters"""
    def f():
        th = theta(train); lw = law(train); out = []
        for h in hist_ok():
            X = H.loadX(h)
            if X['w'] is None: continue
            for e in events(X): out.append(dict(e, race=h, w=X['w'], sc=score(X, e['t'], e['s'], th, lw)))
        return out
    return cached(f'hist_{key(train)}.pkl', f)


def fev(Z, E, kind, hl=None):
    """feature tensor (minutes, drivers, status). 'short': linear decay over K s while the neutralisation lasts; 'long': 2^(-t/hl min) to the flag. Also active-minute masks, one per event."""
    G = Z['G']; F = np.zeros((len(G), len(Z['AC']), 3)); Ms = []
    for e in E:
        dt = G - e['t']; m = (dt >= 0) & (dt < K) & (G < e['end']) if kind == 'short' else dt >= 0
        w = np.where(m, 1 - dt / K if kind == 'short' else 2. ** (-np.maximum(dt, 0) / 60 / hl), 0); F[:, :, ST.index(e['s'])] += w[:, None] * e['sc']['g'][None]; Ms.append(m)
    return F, Ms


def apply(P, F, b):
    L = np.log(np.maximum(P, 1e-5)) + F @ b; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True); p = np.maximum(p, 1e-5); out = p / p.sum(1, keepdims=True)
    q = ~F.any((1, 2)); out[q] = P[q]; return out


def fit_beta(D, per='event', tau=TAU):
    """D = [(P, F, masks, w)]; one observation per event (or per race) = mean winner log loss over its active minutes; N(0, tau) prior on each beta"""
    obs = []
    for P, F, Ms, w in D:
        for m in (Ms if per == 'event' else [np.any(Ms, 0)] if Ms else []):
            if m.any(): obs.append((np.log(np.maximum(P[m], 1e-5)), F[m], w))

    def f(b):
        v = b @ b / (2 * tau ** 2); g = b / tau ** 2
        for L, A, w in obs:
            z = L + A @ b; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
            v += -np.log(np.maximum(p[:, w], 1e-12)).mean(); g = g + (np.einsum('ij,ijk->ik', p, A) - A[:, w]).mean(0)
        return v, g
    r = minimize(f, np.zeros(3), jac=True, method='L-BFGS-B'); return r.x, r.fun


def clogit(E, tau=TAU):
    """historical conditional logit of the eventual winner: pre-event state (log position, gap, pace, each also x fraction left) + per-status beta*score.
    State coefficients: prior sd 2; score betas: prior sd tau. Returns (beta SC/VSC/RED, all coefs, n)."""
    A = []
    for e in E:
        s = e['sc']; r = s['run']
        if not r[e['w']]: continue
        fl = s['left'] / max(1, s['NL']); g = np.minimum(s['gap'] / 10, 6); lp = -np.log(np.maximum(s['pos'], 1))
        x = np.column_stack([lp, lp * fl, -g, -g * fl, -s['mean'], -s['mean'] * fl] + [s['g'] * (e['s'] == q) for q in ST])
        A.append((x[r], int(np.flatnonzero(np.flatnonzero(r) == e['w'])[0])))
    pr = np.r_[np.full(6, 2.), np.full(3, tau)]

    def f(b):
        v = (b ** 2 / pr ** 2).sum() / 2; g = b / pr ** 2
        for x, w in A:
            z = x @ b; z = z - z.max(); p = np.exp(z); p /= p.sum(); v -= np.log(max(p[w], 1e-12)); g = g + p @ x - x[w]
        return v, g
    r = minimize(f, np.zeros(9), jac=True, method='L-BFGS-B'); return r.x[6:], r.x, len(A)
