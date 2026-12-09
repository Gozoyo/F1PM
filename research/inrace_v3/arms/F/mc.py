"""Patched copy of inrace_mc.simulate (v2) plus a wrapper of inrace_mc.state. With th['lam'] absent and N=5000 it reproduces v2 exactly (test_F.py).
Changes: (1) faster exact re-ordering; (2) th['lam'] (overtaking hazard): an attacker passes only if its advantage exceeds an Exp(mean 1/lam) draw; a car that fails is held 0.3 s behind
(no banked virtual lead); pairs where one car stopped this lap are free; (3) state(): slope prior = practice long runs combined with the pooled prior (th['net0'], th['net0_var'])."""
import numpy as np, panel as Q
M = Q.M; N = 2000; FOLLOW = .3; _Z = {}


def draws(D, n):
    k = (D, n, N)
    if k not in _Z:
        g = np.random.default_rng(M.SEED)
        _Z[k] = dict(p=g.standard_normal((N, D)).astype('f4'), e=g.standard_normal((n, N, D)).astype('f4'), u=g.random((n, N)), d=g.random((n, N, D)).astype('f4'),
                     s=g.random((N, D)), st=g.random((n, N, D)).astype('f4'), sl=g.standard_normal((N, 3)).astype('f4'), r=g.standard_normal((N, D)).astype('f4'))
        _Z[k]['x'] = np.random.default_rng(M.SEED + 1).exponential(size=(n, N, D)).astype('f4')
    return _Z[k]


def state(X, T, th):
    if 'net0' not in th: return M.state(X, T, th)
    old = M.net_prior

    def np2(X_, dflt):
        m, se = old(X_, dflt); v = se ** 2 + th['tau'] ** 2; w0 = 1 / np.asarray(th['net0_var']); V = 1 / (1 / v + w0); return V * (m / v + np.asarray(th['net0']) * w0), np.sqrt(V)
    M.net_prior = np2
    try: return M.state(X, T, {**th, 'tau': 0.})
    finally: M.net_prior = old


def resort(c, order, thr):
    """bubble until no pair (front i, back i+1) with c[back] < c[front] - thr[back]; thr scalar, or (N,D) by car"""
    const = np.isscalar(thr); t = None if const else np.take_along_axis(thr, order, 1)
    rows = np.flatnonzero((c[:, 1:] < c[:, :-1] - (thr if const else t[:, 1:])).any(1))
    if not len(rows): return c, order
    C = c[rows].T.copy(); O = order[rows].T.copy(); Th = None if const else t[rows].T.copy(); D = len(C)
    for _ in range(D):
        mv = False
        for i in range(D - 1):
            m = np.flatnonzero(C[i + 1] < C[i] - (thr if const else Th[i + 1]))
            if len(m):
                mv = True
                for a in ((C, O) if const else (C, O, Th)): z = a[i, m]; a[i, m] = a[i + 1, m]; a[i + 1, m] = z
        if not mv: break
    c = c.copy(); order = order.copy(); c[rows] = C.T; order[rows] = O.T; return c, order


def free_over(c, order, stop):
    """cars that stopped this lap (or are out) are re-inserted by time among the others, whose relative order is kept"""
    st = np.take_along_axis(stop, order, 1); rows = np.flatnonzero(st.any(1)); cc, oo = c[rows], order[rows]; ss = st[rows] | (cc > 1e5)
    key = np.maximum.accumulate(np.where(ss, -1e9, cc), 1); key = np.where(ss, cc, key); ix = np.argsort(key, 1, kind='stable'); c = c.copy(); order = order.copy()
    c[rows] = np.take_along_axis(cc, ix, 1); order[rows] = np.take_along_axis(oo, ix, 1); return c, order


def simulate(s, th):
    D = len(s['run']); Z = draws(D, 74 if s['NL'] <= 73 else 84); run = s['run']; NL = s['NL']; lap = s['lap']; rem = NL - lap; rw = np.arange(N)[:, None]; lam = th.get('lam')
    cum = np.where(run, s['gap'], 1e6)[None].repeat(N, 0)
    order = np.argsort(np.where(run, s['pos'], 900 + np.arange(D)), kind='stable')[None].repeat(N, 0)
    if rem == 0: return (np.bincount(order[:, 0], minlength=D) + .5) / (N + .5 * D)
    p = s['mean'] + s['sd'] * Z['p']; age = s['age'][None].repeat(N, 0).astype(float); comp = np.maximum(s['comp'], 0)[None].repeat(N, 0).copy()
    owed = s['owed'][None].repeat(N, 0).copy(); alt = np.where(s['comp'] == 2, 1, 2); sl = np.maximum(s['slope'] + s['slsd'] * Z['sl'], 0.)

    def grid_start(mask):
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
        # cheap-stop rule as in v2
        gain = s_l * age * left; pays = np.where(neu[:, None], gain > th['pit_neu'], (gain > th['pit_green']) & (Z['st'][L] < M.HSTOP))
        stop = alive & ~red[:, None] & ((owed & ((stoplap == L) | neu[:, None])) | pays)
        if stop.any():
            cum = cum + np.where(stop, np.where(neu[:, None], th['pit_neu'], th['pit_green']), 0); comp = np.where(stop & owed, alt, comp)
            age = np.where(stop, 0, age); owed &= ~stop
        c = np.take_along_axis(cum, order, 1)
        if lam is None: c, order = resort(c, order, th.get('thr', M.PASS))
        else:
            if stop.any(): c, order = free_over(c, order, stop)
            thr = Z['x'][L] / lam; thr = np.where(neu[:, None], 1e3, thr); thr = np.where(stop, 0., thr)   # no on-track passing under SC/VSC; 1e3 s still releases retired cars
            c, order = resort(c, order, thr); st = np.take_along_axis(stop, order, 1); C = c.copy()
            for i in range(1, D):
                h = ~st[:, i] & ~st[:, i - 1] & (C[:, i] < 1e5) & (C[:, i - 1] < 1e5) & (C[:, i] < C[:, i - 1] + FOLLOW); C[:, i] = np.where(h, C[:, i - 1] + FOLLOW, C[:, i])
            cum = np.empty_like(cum); np.put_along_axis(cum, order, C, 1)
    cnt = np.bincount(order[:, 0], minlength=D); return (cnt + .5) / (N + .5 * D)
