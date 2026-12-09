"""Arm B training. Penalties / boosting configuration: leave-race-out CV on 2023-24 only; 2025 = validation (scored once); refit 2023-25 -> models.pkl, train_report.json."""
import features as F, numpy as np, pickle, json, time
import xgboost as xgb
from multiprocessing import Pool
LAMS = [.01, .03, .1, .3, 1., 3., 10., 30.]; CFG = [dict(max_depth=d, min_child_weight=m) for d in (2, 3) for m in (10, 50, 150)]; NR = 400; STEP = 10
DES = dict(logit=F.logit_X, base=F.base_X, gbm=F.gbm_X); EPS = 1e-5; SEED = 598


def soft(u): u = u - u.max(-1, keepdims=True); e = np.exp(u); return e / e.sum(-1, keepdims=True)
def floor(p): p = np.maximum(p, EPS); return p / p.sum(-1, keepdims=True)
def ll(p, w): return float(-np.log(np.clip(p[:, w], 1e-4, 1)).mean())


def fit_logit(Xs, ws, lam, b0=None):
    """Xs list of (minutes, drivers, k); loss = sum over races of mean minute NLL + lam/2 |b|^2 on standardised columns"""
    A = np.concatenate([x.reshape(-1, x.shape[-1]) for x in Xs]); mu, sd = A.mean(0), A.std(0) + 1e-9; Z = [(x - mu) / sd for x in Xs]; k = len(mu); b = np.zeros(k) if b0 is None else b0.copy()

    def o(b, h=True):
        f = lam / 2 * b @ b; g = lam * b; H = lam * np.eye(k)
        for z, w in zip(Z, ws):
            p = soft(z @ b); f -= np.log(np.maximum(p[:, w], 1e-300)).mean()
            if h:
                m = (p[:, None] @ z)[:, 0]; g = g - (z[:, w] - m).mean(0); q = z.reshape(-1, k); H = H + ((q * p.reshape(-1, 1)).T @ q - m.T @ m) / len(z)
        return (f, g, H) if h else f
    for _ in range(60):
        f, g, H = o(b); s = np.linalg.solve(H, g); t = 1.
        while o(b - t * s, False) > f and t > 1e-6: t /= 2
        b = b - t * s
        if np.abs(t * s).max() < 1e-4: break
    return dict(b=b, mu=mu, sd=sd, lam=lam)


def pred_logit(m, X): return soft((X - m['mu']) / m['sd'] @ m['b'])


def fit_gbm(Xs, ws, cfg, n):
    """gradient boosting with a within-minute softmax objective; row weight 100 / minutes (each race weighs the same); monotone in gap, rank, pace ... (a priori)"""
    shp = [x.shape[:2] for x in Xs]; A = np.concatenate([x.reshape(-1, x.shape[-1]) for x in Xs]); y = np.concatenate([np.tile(np.eye(s[1])[w], (s[0], 1)).ravel() for s, w in zip(shp, ws)]); wt = np.concatenate([np.full(s[0] * s[1], 100 / s[0]) for s in shp])
    ln = np.concatenate([np.full(s[0], s[1]) for s in shp]); st = np.r_[0, np.cumsum(ln)[:-1]]

    def obj(u, d):
        e = np.exp(u - np.repeat(np.maximum.reduceat(u, st), ln)); p = e / np.repeat(np.add.reduceat(e, st), ln); return (p - y) * wt, np.maximum(p * (1 - p), 1e-6) * wt
    par = dict(eta=.05, subsample=.6, colsample_bytree=.5, reg_lambda=5., tree_method='hist', max_bin=64, nthread=1, seed=SEED, base_score=0., disable_default_eval_metric=1, monotone_constraints='(' + ','.join(str(F.GMONO.get(c, 0)) for c in F.GN) + ')', **cfg)
    return xgb.train(par, xgb.DMatrix(A, label=y), n, obj=obj)


def pred_gbm(m, X, n=None):
    u = m.predict(xgb.DMatrix(X.reshape(-1, X.shape[-1])), output_margin=True, iteration_range=(0, n) if n else (0, 0)); return soft(u.reshape(X.shape[:2]).astype(float))


_D = {}


def data(ids):
    for c in ids:
        if c not in _D:
            o = F.table(c); _D[c] = dict(w=o['w'], **{k: f(o['R'].astype(float)) for k, f in DES.items()})
    return _D


def fold(a):
    """held-out race c: probabilities per hyper-parameter"""
    kind, c, ids = a; Dt = data(ids); tr = [q for q in ids if q != c]; ws = [Dt[q]['w'] for q in tr]; out = {}
    if kind in ('logit', 'base'):
        b = None
        for lam in LAMS[::-1]:
            m = fit_logit([Dt[q][kind] for q in tr], ws, lam, b); b = m['b']; out[lam] = pred_logit(m, Dt[c][kind])
    else:
        for j, cfg in enumerate(CFG):
            m = fit_gbm([Dt[q]['gbm'] for q in tr], ws, cfg, NR)
            for n in range(20, NR + 1, STEP): out[j, n] = pred_gbm(m, Dt[c]['gbm'], n).astype('f4')
    print(kind, c, flush=True); return kind, c, out


def ens(a, b, w): return soft(w * np.log(floor(a)) + (1 - w) * np.log(floor(b)))


def calib(P, ws):
    """race-weighted reliability table over all (minute, driver) probabilities; slope = temperature that would have been best (diagnostic only)"""
    from scipy.optimize import minimize_scalar
    e = [0, .01, .03, .1, .2, .35, .5, .65, .8, .9, .97, 1.0001]; p = np.concatenate([x.ravel() for x in P]); y = np.concatenate([np.tile(np.eye(x.shape[1])[w], (len(x), 1)).ravel() for x, w in zip(P, ws)]); wt = np.concatenate([np.full(x.size, 1 / len(x)) for x in P]); r = []
    for a, b in zip(e[:-1], e[1:]):
        m = (p >= a) & (p < b)
        if m.any(): r.append((a, b, float(np.average(p[m], weights=wt[m])), float(np.average(y[m], weights=wt[m])), float(wt[m].sum())))
    t = minimize_scalar(lambda t: np.mean([ll(soft(t * np.log(floor(x))), w) for x, w in zip(P, ws)]), bounds=(.2, 4), method='bounded').x
    return dict(table=r, ece=sum(abs(q[2] - q[3]) * q[4] for q in r) / len(P), slope=float(t))


if __name__ == '__main__':
    t0 = time.time(); A, V = F.hist_ids((2023, 2024)), F.hist_ids((2025,)); Dt = data(A + V); rep = dict(n_train=len(A), n_val=len(V), lams=LAMS, cfg=CFG)
    with Pool(5) as p: R = list(p.imap_unordered(fold, [(k, c, A) for k in ('base', 'logit', 'gbm') for c in A], chunksize=1))
    O = {}
    for k, c, o in R: O.setdefault(k, {})[c] = o
    cv = {k: {h: float(np.mean([ll(O[k][c][h], Dt[c]['w']) for c in A])) for h in O[k][A[0]]} for k in O}; best = {k: min(cv[k], key=cv[k].get) for k in cv}; rep['cv'] = {k: {str(h): round(v, 4) for h, v in cv[k].items()} for k in cv}; rep['best'] = {k: str(v) for k, v in best.items()}
    W = {w: float(np.mean([ll(ens(O['logit'][c][best['logit']], O['gbm'][c][best['gbm']], w), Dt[c]['w']) for c in A])) for w in np.round(np.arange(0, 1.01, .1), 1)}; we = min(W, key=W.get); rep['ens_w_logit'] = float(we); rep['ens_cv'] = {str(k): v for k, v in W.items()}

    def fitall(ids):
        ws = [Dt[q]['w'] for q in ids]; j, n = best['gbm']
        return dict(base=fit_logit([Dt[q]['base'] for q in ids], ws, best['base']), logit=fit_logit([Dt[q]['logit'] for q in ids], ws, best['logit']), gbm=fit_gbm([Dt[q]['gbm'] for q in ids], ws, CFG[j], n), w=float(we))

    def allp(m, d):
        b, l, g = pred_logit(m['base'], d['base']), pred_logit(m['logit'], d['logit']), pred_gbm(m['gbm'], d['gbm']); return dict(base=floor(b), logit=floor(l), gbm=floor(g), ens=floor(ens(l, g, m['w'])))
    m1 = fitall(A); PV = {c: allp(m1, Dt[c]) for c in V}; ws = [Dt[c]['w'] for c in V]; rep['val'] = {}
    for k in ('base', 'logit', 'gbm', 'ens'):
        P = [PV[c][k] for c in V]; l = np.array([ll(x, w) for x, w in zip(P, ws)]); ph = [F.table(c)['frac'] for c in V]; bs = [ll(PV[c]['base'], Dt[c]['w']) for c in V]
        seg = [float(np.nanmean([(-np.log(np.clip(x[:, w], 1e-4, 1)))[(f >= a) & (f < b)].mean() for x, w, f in zip(P, ws, ph)])) for a, b in ((0, .25), (.25, .75), (.75, 2))]
        d = l - bs; ix = np.random.default_rng(1).integers(0, len(d), (10000, len(d))); q = np.quantile(d[ix].mean(1), [.025, .975])
        rep['val'][k] = dict(ll=float(l.mean()), vs_base=float(d.mean()), ci=q.tolist(), wins=int((d < 0).sum()), brier=float(np.mean([((x - np.eye(x.shape[1])[w]) ** 2).sum(1).mean() for x, w in zip(P, ws)])), phase=seg, calib=calib(P, ws), per_race=dict(zip(V, l.round(3).tolist())))
        print(k, {a: b for a, b in rep['val'][k].items() if a not in ('calib', 'per_race')}, 'ECE', round(rep['val'][k]['calib']['ece'], 4), 'slope', round(rep['val'][k]['calib']['slope'], 2))
    m2 = fitall(A + V); m2['names'] = list(F.logit_f(F.table(A[0])['R'].astype(float))); m2['val_best'] = min(('logit', 'gbm', 'ens'), key=lambda k: rep['val'][k]['ll'])
    m2['gbm_raw'] = bytes(m2['gbm'].save_raw('json')); del m2['gbm']; (F.B / 'models.pkl').write_bytes(pickle.dumps(m2)); rep['coef_std'] = dict(sorted(zip(m2['names'], m2['logit']['b'].round(3).tolist()), key=lambda z: -abs(z[1]))); rep['val_best'] = m2['val_best']; rep['sec'] = time.time() - t0
    (F.B / 'cache' / 'oof.pkl').write_bytes(pickle.dumps({c: dict(logit=O['logit'][c][best['logit']], gbm=O['gbm'][c][best['gbm']], w=Dt[c]['w']) for c in A})); (F.B / 'cache' / 'val.pkl').write_bytes(pickle.dumps(PV))
    (F.B / 'train_report.json').write_text(json.dumps(rep, indent=1)); print(rep['best'], rep['ens_w_logit'], rep['val_best'], rep['sec']); print(rep['cv']['logit'], rep['cv']['base'])
