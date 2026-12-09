"""Round 9 in-race library. Metric / trading / S1 / Shin / recalibration code copied verbatim from round8/ir.py (round8 modules are not
imported because their write guard points at round8)."""
from r9 import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
PH = [0, .25, .5, .75, 1.0001]; PHN = ['0-25%', '25-50%', '50-75%', '75-100%']
LB = [0, .10, .25, .50, .75, .90, 1.0001]; LBN = ['0-10%', '10-25%', '25-50%', '50-75%', '75-90%', '90-100%']
PB = [0, .10, .30, .50, .70, .90, 1.0001]; PBN = ['<10c', '10-30c', '30-50c', '50-70c', '70-90c', '>=90c']
R18 = ['AUS', 'CHI', 'JAP', 'MIA', 'MON', 'BAR', 'AUT', 'BRI', 'BEL', 'HUN', 'DUT', 'ITA', 'SPA', 'AZE', 'SIN', 'MEX', 'LASV', 'QATA']


def lg(p, c=8.): p = np.clip(p, 1e-4, 1 - 1e-4); return np.clip(np.log(p / (1 - p)), -c, c)


def lagd(x, h):
    i = np.maximum(np.arange(len(x)) - h, 0); return x - x[i]


def metrics(P, d):
    P = np.asarray(P, float); T, J = P.shape; w = d['w']; y = np.zeros(J); y[w] = 1
    pw = P[:, w]; ll = -np.log(np.maximum(pw, 1e-4)); br = ((P - y) ** 2).sum(1)
    g = (P > pw[:, None] + 1e-12).sum(1); e = (np.abs(P - pw[:, None]) <= 1e-12).sum(1)
    top1 = (g == 0) / e
    pc = np.clip(P, 1e-4, 1 - 1e-4); bll = -(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean(1)
    o = dict(bll=bll.mean(), ll=ll.mean(), brier=br.mean(), pw=pw.mean(), top1=top1.mean())
    fr = d['frac']
    for k, nm in enumerate(PHN):
        m = (fr >= PH[k]) & (fr < PH[k + 1]); o['ll_' + nm] = ll[m].mean() if m.any() else np.nan
    return o


def trades(P, d, delta, stake=10.):
    """first qualifying minute per (driver, side); decision on minute t quotes, fill at t+1; hold to settlement (round8)"""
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


def rmin(d):
    rem = np.maximum(d['NL'] - d['lap'], .1).astype(float); el = (np.asarray(d['G'], float) - d['T0']) / 60; done = d['NL'] - rem
    mpl = np.where(done >= 2, el / np.maximum(done, 1e-9), 1.6); mpl = np.clip(mpl, .9, 4.); return rem * mpl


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
    lam = np.maximum(np.where(yes, lamY, lamN), 1e-4); S = np.exp(-lam * rmin(d)[:, None])
    return clipn(np.where(yes, S, 1 - S))


def mid0(d): m = d['mid']; return np.where(np.isfinite(m) & (m > 0), m, .0005)
def raw_mid(d): return np.clip(mid0(d), 1e-4, 1)
def prop(d): m = mid0(d); return m / m.sum(1, keepdims=True)


def shin(m):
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


def fit_recal(DS):
    X = np.vstack([recal_feats(d).reshape(-1, 5) for d in DS]); Y = np.concatenate([np.tile((np.arange(d['pa'].shape[1]) == d['w']).astype(float), len(d['G'])) for d in DS])
    sc = StandardScaler().fit(X); return sc, LogisticRegression(C=1., max_iter=2000).fit(sc.transform(X), Y)


def recal_forecast(d, model):
    sc, m = model; X = recal_feats(d); T, J, p = X.shape; q = m.predict_proba(sc.transform(X.reshape(-1, p)))[:, 1].reshape(T, J); return clipn(q / q.sum(1, keepdims=True))


def load26():
    """2026 minute panels (round 8 cache, read-only) with leader index per minute from round7 lap tables"""
    D = load_pkl(REV / 'round8' / 'cache' / 'inrace.pkl'); LAPS = {r['meta']['code']: r for r in load_pkl(REV / 'round7' / 'cache' / 'laps.pkl')}
    for c, d in D.items():
        r = LAPS[c]; rows = {x['n']: x for x in r['rows']}; d['lap_rows'] = rows; d['T0'] = float(r['T0'])
        d['leader'] = np.array([d['AC'].index(rows[n]['leader']) if n in rows and rows[n]['leader'] in d['AC'] else -1 for n in d['lap']])
        d['src'] = 'K26'
    return D


def lap_index(d):
    """first minute of each lap n (0..NL-1) that has a following minute (round 7 lap18 convention)"""
    ns, ks = [], []; nm = len(d['G'])
    for n in range(0, d['NL'] + 1):
        idx = np.where(d['lap'] == n)[0]
        if len(idx) == 0 or idx[0] + 1 >= nm: continue
        ns.append(n); ks.append(int(idx[0]))
    return np.array(ns), np.array(ks)
