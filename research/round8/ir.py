"""In-race library for round 8: metrics, paper trading, survival forecasters S1/S2/S3, price mappings. See PROTOCOL.md."""
from r8 import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import inrace_data as ID
DATA = ID.build(); RACES = ID.RACES; PRIMARY = ID.PRIMARY
IXF = ID.F.IX
PH = [0, .25, .5, .75, 1.0001]; PHN = ['0-25%', '25-50%', '50-75%', '75-100%']
DELTAS = [.02, .05, .10, .15, .20, .30]


def lg(p, c=8.): p = np.clip(p, 1e-4, 1 - 1e-4); return np.clip(np.log(p / (1 - p)), -c, c)


def lagd(x, h):
    """x(t) - x(t-h) along axis 0 (first rows use row 0)"""
    i = np.maximum(np.arange(len(x)) - h, 0); return x - x[i]


# ---------------------------------------------------------------- metrics
def metrics(P, d):
    P = np.asarray(P, float); T, J = P.shape; w = d['w']; y = np.zeros(J); y[w] = 1
    pw = P[:, w]; ll = -np.log(np.maximum(pw, 1e-4)); br = ((P - y) ** 2).sum(1)
    g = (P > pw[:, None] + 1e-12).sum(1); e = (np.abs(P - pw[:, None]) <= 1e-12).sum(1)
    top1 = (g == 0) / e; top3 = np.where(g >= 3, 0., np.minimum(1., (3 - g) / e))
    mid = np.where(np.isfinite(d['mid']), d['mid'], 0); jl = mid.argmax(1); yl = (jl == w).astype(float); pl = np.clip(P[np.arange(T), jl], 1e-4, 1 - 1e-4)
    lll = -(yl * np.log(pl) + (1 - yl) * np.log(1 - pl)); brl = (pl - yl) ** 2
    t3 = np.argsort(-mid, 1)[:, :3]; p3 = np.clip(np.take_along_axis(P, t3, 1), 1e-4, 1 - 1e-4); y3 = (t3 == w).astype(float)
    ll3 = -(y3 * np.log(p3) + (1 - y3) * np.log(1 - p3)).mean(1); br3 = ((p3 - y3) ** 2).mean(1)
    pc = np.clip(P, 1e-4, 1 - 1e-4); bll = -(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean(1)
    o = dict(bll=bll.mean(), ll=ll.mean(), brier=br.mean(), pw=pw.mean(), top1=top1.mean(), top3=top3.mean(), ll_lead=lll.mean(), brier_lead=brl.mean(), ll_top3=ll3.mean(), brier_top3=br3.mean())
    fr = d['frac']
    for k, nm in enumerate(PHN):
        m = (fr >= PH[k]) & (fr < PH[k + 1]); o['ll_' + nm] = ll[m].mean() if m.any() else np.nan; o['ll_lead_' + nm] = lll[m].mean() if m.any() else np.nan
    return o


def calib_rows(P, d):
    J = P.shape[1]; y = (np.arange(J) == d['w']).astype(float); return np.asarray(P, float).ravel(), np.tile(y, P.shape[0])


# ---------------------------------------------------------------- paper trading
def trades(P, d, delta, stake=10.):
    """first qualifying minute per (driver, side); decision on minute t quotes, fill at t+1; hold to settlement"""
    bid, ask = d['bid'], d['ask']; T, J = P.shape; out = []
    for j in range(J):
        y = float(j == d['w'])
        for side in ('YES', 'NO'):
            for t in range(T - 1):
                if side == 'YES':
                    a = ask[t, j]
                    if not (np.isfinite(a) and .01 <= a <= .99): continue
                    if P[t, j] - a - fee(a) > delta:
                        a1 = ask[t + 1, j]
                        if not (np.isfinite(a1) and .01 <= a1 <= .99): continue
                        out.append(dict(j=j, side=side, t=t, p=P[t, j], fill=a1, pnl=stake * (y - a1 - fee(a1)) / (a1 + fee(a1)))); break
                else:
                    b = bid[t, j]
                    if not np.isfinite(b): continue
                    n = 1 - b
                    if not (.01 <= n <= .99): continue
                    if (1 - P[t, j]) - n - fee(n) > delta:
                        b1 = bid[t + 1, j]
                        if not np.isfinite(b1): continue
                        n1 = 1 - b1
                        if not (.01 <= n1 <= .99): continue
                        out.append(dict(j=j, side=side, t=t, p=P[t, j], fill=n1, pnl=stake * ((1 - y) - n1 - fee(n1)) / (n1 + fee(n1)))); break
    return out


def pick_delta(Ptrain):
    """Ptrain: {race: P}; returns delta with best total training P&L, or None if all <= 0"""
    tot = {dl: sum(t['pnl'] for c, P in Ptrain.items() for t in trades(P, DATA[c], dl)) for dl in DELTAS}
    best = max(tot, key=tot.get); return (best if tot[best] > 0 else None), tot


# ---------------------------------------------------------------- S1
def s1_raw(d, k, sign):
    pa = np.clip(d['pa'], 1e-4, 1 - 1e-4); yes = pa >= .5
    DY = np.vstack([np.zeros((1, pa.shape[1])), np.diff(np.log(pa), axis=0)]); DN = np.vstack([np.zeros((1, pa.shape[1])), np.diff(np.log(1 - pa), axis=0)])
    a = 2 / (k + 1); L = 3 * k; wts = (1 - a) ** np.arange(L); wts /= wts.sum(); T = len(pa)
    def ew(X, f):
        o = np.zeros_like(X)
        for t in range(T):
            lo = max(1, t - L + 1); seg = f(X[lo:t + 1][::-1]) if t >= 1 else np.zeros((1, X.shape[1]))
            ww = wts[:len(seg)]; o[t] = (ww[:, None] * seg).sum(0) / ww.sum()
        return o
    if sign == 'abs': rY, rN = ew(DY, np.abs), ew(DN, np.abs); lamY, lamN = rY, rN
    else:
        rY, rN = ew(DY, lambda z: z), ew(DN, lambda z: z)
        lamY, lamN = (np.maximum(0, -rY), np.maximum(0, -rN)) if sign == 'down' else (np.maximum(0, rY), np.maximum(0, rN))
    lam = np.maximum(np.where(yes, lamY, lamN), 1e-4); S = np.exp(-lam * d['Rmin'][:, None])
    return clipn(np.where(yes, S, 1 - S))


S1GRID = [(k, s) for s in ('down', 'up', 'abs') for k in (3, 5, 10, 20)]
_S1C = {}


def s1_all(c):
    if c not in _S1C: _S1C[c] = {ks: s1_raw(DATA[c], *ks) for ks in S1GRID}
    return _S1C[c]


def s1(target, train):
    sc = {ks: np.mean([metrics(s1_all(c)[ks], DATA[c])['ll'] for c in train]) for ks in S1GRID}; ks = min(sc, key=sc.get)
    return s1_all(target)[ks], ks


# ---------------------------------------------------------------- S2 / S3 hazard regression
def base_feats(d, use_model=False):
    """frozen covariates per (minute, driver); laps-remaining terms are added per projected step"""
    pa = np.clip(d['pa'], 1e-4, 1 - 1e-4); lp = np.log(pa); R = d['R']; rank = R[..., IXF['rank']]; L = (rank == 1).astype(float)
    gapL = np.log1p(np.clip(np.nan_to_num(R[..., IXF['gap']], nan=60.), 0, 60)); beh = np.log1p(np.clip(np.nan_to_num(R[..., IXF['behind']], nan=60.), 0, 60))
    f = dict(lgt=lg(pa), d1=lagd(lp, 1), d5=lagd(lp, 5), d15=lagd(lp, 15), lead=L, lead_gap2=L * beh, gapL=(1 - L) * gapL)
    st = d['stat']; f['SC'] = np.broadcast_to((st == 'SC')[:, None], pa.shape).astype(float); f['VSC'] = np.broadcast_to((st == 'VSC')[:, None], pa.shape).astype(float); f['RED'] = np.broadcast_to((st == 'RED')[:, None], pa.shape).astype(float)
    if use_model: f['lA3'] = lg(d['A3'])
    return f


STEPF = ['lrem', 'frem', 'lgt_frem'] + []


def design(f, rem, NL, stat_on, use_model):
    """stack features; rem (array broadcastable) laps remaining at the projected step; stat_on: keep status dummies (first step)"""
    fr = rem / NL; cols = [f['lgt'], f['d1'], f['d5'], f['d15'], np.log1p(rem) + 0 * f['lgt'], fr + 0 * f['lgt'], f['lgt'] * fr, f['lead'], f['lead_gap2'], f['gapL'],
                          f['SC'] * stat_on, f['VSC'] * stat_on, f['RED'] * stat_on]
    if use_model: cols += [f['lA3'], f['lA3'] * fr]
    return np.stack(np.broadcast_arrays(*cols), -1)


def hazard_rows(c, use_model):
    d = DATA[c]; lap = d['lap']; NL = d['NL']; f = base_feats(d, use_model); X, Y = [], []
    ns, ks = [], []
    for n in range(0, NL):
        i = np.where(lap == n)[0]
        if len(i): ns.append(n); ks.append(i[0])
    pa = d['pa'][ks]; alive = np.ones(pa.shape[1], bool)
    for r, (n, t) in enumerate(zip(ns, ks)):
        ev = alive & (pa[r] < .02)
        fx = {k: v[t] for k, v in f.items()}; Xr = design(fx, np.full(pa.shape[1], float(NL - n)), NL, 1., use_model)
        X.append(Xr[alive]); Y.append(ev[alive].astype(float)); alive = alive & ~ev
    return np.vstack(X), np.concatenate(Y)


_HR = {}


def fit_hazard(train, use_model):
    X, Y = zip(*[_HR.setdefault((c, use_model), hazard_rows(c, use_model)) for c in train]); X = np.vstack(X); Y = np.concatenate(Y)
    sc = StandardScaler().fit(X); m = LogisticRegression(C=1., max_iter=2000).fit(sc.transform(X), Y); return sc, m, int(len(Y)), int(Y.sum())


def s2_forecast(c, model, use_model):
    sc, m = model[0], model[1]; d = DATA[c]; NL = d['NL']; f = base_feats(d, use_model); T, J = d['pa'].shape; logS = np.zeros((T, J))
    beta = m.coef_[0] / sc.scale_; b0 = m.intercept_[0] - (m.coef_[0] * sc.mean_ / sc.scale_).sum()
    for t in range(T):
        n0 = int(min(d['lap'][t], NL - 1)); steps = np.arange(n0, NL); rems = (NL - steps).astype(float)
        fx = {k: v[t][None, :] for k, v in f.items()}
        Z = design(fx, rems[:, None], NL, (np.arange(len(steps)) == 0)[:, None].astype(float), use_model)   # (steps, J, p)
        h = 1 / (1 + np.exp(-(Z @ beta + b0))); logS[t] = np.log(np.clip(1 - h, 1e-12, 1)).sum(0)
    S = np.exp(logS - logS.max(1, keepdims=True)); return clipn(S / S.sum(1, keepdims=True))


# ---------------------------------------------------------------- price mappings
def mid0(d): m = d['mid']; return np.where(np.isfinite(m) & (m > 0), m, .0005)


def prop(d): m = mid0(d); return m / m.sum(1, keepdims=True)


def power_p(m, k): z = np.exp(k * np.log(m)); return z / z.sum(-1, keepdims=True)


def fit_power(mats_w):
    """mats_w: list of (mid matrix (T,J) or vector, winner) ; maximise mean (per race) winner log-lik"""
    def f(k): return -np.mean([np.mean(np.log(np.maximum(np.atleast_2d(power_p(m, k))[:, w], 1e-4))) for m, w in mats_w])
    g = np.linspace(.5, 3, 26); k = g[np.argmin([f(x) for x in g])]
    for h in (.05, .01): z = k + np.arange(-5, 6) * h; z = z[z > 0]; k = z[np.argmin([f(x) for x in z])]
    return float(k)


def shin(m):
    """Shin probabilities per row from implied prices m (rows sum S>1); proportional if S<=1"""
    m = np.atleast_2d(np.asarray(m, float)); out = np.zeros_like(m)
    for r in range(len(m)):
        pi = m[r]; S = pi.sum()
        if S <= 1: out[r] = pi / S; continue
        def tot(z): return (np.sqrt(z * z + 4 * (1 - z) * pi * pi / S) - z).sum() / (2 * (1 - z))
        lo, hi = 0., .99
        for _ in range(80):
            z = (lo + hi) / 2
            if tot(z) > 1: lo = z
            else: hi = z
        p = (np.sqrt(z * z + 4 * (1 - z) * pi * pi / S) - z) / (2 * (1 - z)); out[r] = p / p.sum()
    return out


def recal_feats(d):
    pa = np.clip(d['pa'], 1e-4, 1 - 1e-4); l = lg(pa); fr = np.broadcast_to((1 - d['frac'])[:, None], pa.shape)
    return np.stack([l, lagd(l, 1), lagd(l, 5), lagd(l, 15), l * fr], -1)


def fit_recal(train):
    X = np.vstack([recal_feats(DATA[c]).reshape(-1, 5) for c in train]); Y = np.concatenate([np.tile((np.arange(DATA[c]['pa'].shape[1]) == DATA[c]['w']).astype(float), len(DATA[c]['G'])) for c in train])
    sc = StandardScaler().fit(X); return sc, LogisticRegression(C=1., max_iter=2000).fit(sc.transform(X), Y)


def recal_forecast(c, model):
    sc, m = model; X = recal_feats(DATA[c]); T, J, p = X.shape; q = m.predict_proba(sc.transform(X.reshape(-1, p)))[:, 1].reshape(T, J); return clipn(q / q.sum(1, keepdims=True))
