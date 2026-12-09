"""Part 1: rolling-origin tree models at T1 (see PROTOCOL.md). Writes p1_preds.pkl, p1_results.json, p1 tables."""
from mlcommon import *
import p1_features as PF, pl as P, xgboost as xgb, pandas as pd, time, warnings
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from scipy.optimize import minimize
warnings.filterwarnings('ignore')
FIRST = 10; EPS = 1e-4; NF = len(PF.FEATS); PEN = PF.FEATS.index('pen')
XCFG = [dict(max_depth=d, min_child_weight=m) for d in (2, 3) for m in (1, 5)]; XR = [25, 50, 100, 200, 400]
HCFG = [dict(max_leaf_nodes=a, min_samples_leaf=b) for a in (4, 8) for b in (10, 40)]; HR = [25, 50, 100, 200]
RCFG = [dict(max_depth=d, min_samples_leaf=m) for d in (3, 5, None) for m in (5, 20)]
KCFG = [dict(max_depth=d) for d in (2, 3)]; BETA = [.25, .5, 1, 2, 4, 8]
REL = lambda o: np.where(o == 1, 4, np.where(o == 2, 3, np.where(o == 3, 2, np.where(o <= 10, 1, 0))))


def norm(p): p = np.maximum(p, EPS); return p / p.sum()
def odds(p): p = np.clip(p, EPS, 1 - EPS); return P.soft(np.log(p / (1 - p)))
def wll(p, r): return -np.log(p[r['w']])
def stack(rows, drop=()): keep = [k for k in range(NF) if k not in drop]; return np.vstack([r['X'][:, keep] for r in rows]), np.concatenate([(np.arange(len(r['ac'])) == r['w']).astype(float) for r in rows])
def split(v, rows): o = np.cumsum([0] + [len(r['ac']) for r in rows]); return [v[a:b] for a, b in zip(o, o[1:])]


def xgb_fit(rows, cfg, n, drop=(), obj='binary:logistic', rel=False):
    X, y = stack(rows, drop)
    if rel: y = np.concatenate([REL(r['order']) for r in rows])
    d = xgb.DMatrix(X, label=y)
    if obj.startswith('rank'): d.set_group([len(r['ac']) for r in rows])
    par = dict(objective=obj, eta=.05, subsample=.8, colsample_bytree=.8, nthread=1, seed=SEED, **cfg, **({'lambda': 1.} if not obj.startswith('rank') else {}))
    if obj == 'rank:pairwise': par.update(lambdarank_pair_method='mean', lambdarank_num_pair_per_sample=8)
    if obj == 'rank:ndcg': par.update(lambdarank_pair_method='topk', lambdarank_num_pair_per_sample=3)
    return xgb.train(par, d, n)


def xgb_pred(m, rows, n, drop=(), margin=False):
    X, _ = stack(rows, drop); return split(m.predict(xgb.DMatrix(X), iteration_range=(0, n), output_margin=margin), rows)


def inner(tr):
    nv = min(15, max(4, len(tr) // 4)); return tr[:-nv], tr[-nv:]


def sel_xgb(tr, drop=()):
    a, v = inner(tr); best = None
    for c in XCFG:
        m = xgb_fit(a, c, max(XR), drop)
        for n in XR:
            s = np.mean([wll(norm(p), r) for p, r in zip(xgb_pred(m, v, n, drop), v)])
            if best is None or s < best[0]: best = (s, c, n)
    return best[1], best[2]


def sel_hgb(tr):
    a, v = inner(tr); Xa, ya = stack(a); Xv, _ = stack(v); best = None
    for c in HCFG:
        m = HistGradientBoostingClassifier(max_iter=max(HR), learning_rate=.05, early_stopping=False, random_state=SEED, **c).fit(Xa, ya)
        for k, pp in enumerate(m.staged_predict_proba(Xv), 1):
            if k in HR:
                s = np.mean([wll(norm(p), r) for p, r in zip(split(pp[:, 1], v), v)])
                if best is None or s < best[0]: best = (s, c, k)
    return best[1], best[2]


def sel_rf(tr):
    a, v = inner(tr); Xa, ya = stack(a); Xv, _ = stack(v); best = None
    for c in RCFG:
        m = RandomForestClassifier(n_estimators=300, max_features='sqrt', random_state=SEED, n_jobs=1, **c).fit(Xa, ya)
        s = np.mean([wll(norm(p), r) for p, r in zip(split(m.predict_proba(Xv)[:, 1], v), v)])
        if best is None or s < best[0]: best = (s, c)
    return best[1]


def sel_rank(tr, obj):
    a, v = inner(tr); best = None
    for c in KCFG:
        m = xgb_fit(a, c, max(XR), obj=obj, rel=True)
        for n in XR:
            sc = xgb_pred(m, v, n)
            for b in BETA:
                s = np.mean([wll(P.soft(b * u), r) for u, r in zip(sc, v)])
                if best is None or s < best[0]: best = (s, c, n, b)
    return best[1:]


def plrow(r, s): return dict(f={'lg': r['X'][:, 0], 'gap': r['X'][:, 1], 'DF4': r['X'][:, PF.FEATS.index('DF4')], 's': s}, top3=r['top3'], nums=r['ac'])


def lgt(p): p = np.clip(p, 1e-5, 1 - 1e-5); return np.log(p / (1 - p))


def one(i):
    R = ROWS; r = R[i]; tr = R[:i]; assert all(h['T1'] < r['T1'] for h in tr) and r['year'] >= tr[-1]['year']; out = {}; info = {}
    # a) XGB
    c, n = sel_xgb(tr); m = xgb_fit(tr, c, n); p = xgb_pred(m, [r], n)[0]; out['XGB'] = norm(p); out['XGB_odds'] = odds(p); info['XGB'] = (c, n)
    if r['year'] == 2026:
        X, _ = stack([r]); ct = m.predict(xgb.DMatrix(X), pred_contribs=True); info['shap'] = np.abs(ct[:, :-1]).mean(0); info['shap_w'] = ct[r['w'], :-1]
        info['gain'] = m.get_score(importance_type='gain')
    c2, n2 = sel_xgb(tr, (PEN,)); m2 = xgb_fit(tr, c2, n2, (PEN,)); out['XGB_nopen'] = norm(xgb_pred(m2, [r], n2, (PEN,))[0])
    # HGB, RF
    c, n = sel_hgb(tr); Xt, yt = stack(tr); Xr, _ = stack([r]); h = HistGradientBoostingClassifier(max_iter=n, learning_rate=.05, early_stopping=False, random_state=SEED, **c).fit(Xt, yt); p = h.predict_proba(Xr)[:, 1]; out['HGB'] = norm(p); out['HGB_odds'] = odds(p); info['HGB'] = (c, n)
    c = sel_rf(tr); f = RandomForestClassifier(n_estimators=300, max_features='sqrt', random_state=SEED, n_jobs=1, **c).fit(Xt, yt); p = f.predict_proba(Xr)[:, 1]; out['RF'] = norm(p); out['RF_odds'] = odds(p); info['RF'] = c
    # b) rankers
    for nm, obj in (('RK_pair', 'rank:pairwise'), ('RK_ndcg', 'rank:ndcg')):
        c, n, b = sel_rank(tr, obj); k = xgb_fit(tr, c, n, obj=obj, rel=True); out[nm] = P.soft(b * xgb_pred(k, [r], n)[0]); info[nm] = (c, n, b)
    # d) PL on tree strength: OOF logits for training races (5 folds by race), full fit for the target
    c, n = info['XGB']; idx = np.random.default_rng(SEED).permutation(len(tr)); fold = np.empty(len(tr), int); fold[idx] = np.arange(len(tr)) % 5; s_tr = [None] * len(tr)
    for k in range(5):
        a = [tr[j] for j in range(len(tr)) if fold[j] != k]; v = [j for j in range(len(tr)) if fold[j] == k]; mk = xgb_fit(a, c, n)
        for j, p in zip(v, xgb_pred(mk, [tr[j] for j in v], n)): s_tr[j] = lgt(p)
    s_r = lgt(xgb_pred(m, [r], n)[0])
    rows = [plrow(h, s) for h, s in zip(tr, s_tr)]; t = plrow(r, s_r)
    for nm, cols in (('PL_gbm', ['lg', 'gap', 'DF4', 's']), ('PL_gbm_only', ['s'])):
        th = P.fit(rows, cols); u = P.util(th, t, cols); out[nm] = P.soft(u); info[nm] = th[0].tolist()
    return i, out, info


def init(rows): global ROWS; ROWS = rows


def mrpre_fit(sets, lam=1.):
    def o(b):
        f = 0.; g = np.zeros(2)
        for lm, lo, w in sets:
            Z = np.stack([lm, lo], 1); u = Z @ b; p = P.soft(u); f -= np.log(p[w]); g -= Z[w] - p @ Z
        d = b - np.array([1., 0.]); return f + lam / 2 * d @ d, g + lam * d
    return minimize(o, np.array([1., 0.]), jac=True, method='BFGS').x


def mr26(tr, r, pa_tr, pa_r):
    """XGB with base margin logit(pa); config by inner LORO over the training 2026 races"""
    def fit(rows, pas, c, n):
        X, y = stack(rows); d = xgb.DMatrix(X, label=y, base_margin=np.concatenate([lgt(p) for p in pas])); return xgb.train(dict(objective='binary:logistic', eta=.05, subsample=.8, colsample_bytree=.8, nthread=1, seed=SEED, min_child_weight=1, **{'lambda': 5.}, **c), d, n)
    def pred(m, rows, pas, n):
        if n == 0: return [norm(p) for p in pas]
        X, _ = stack(rows); return [norm(q) for q in split(m.predict(xgb.DMatrix(X, base_margin=np.concatenate([lgt(p) for p in pas])), iteration_range=(0, n)), rows)]
    best = None
    for c in (dict(max_depth=1), dict(max_depth=2)):
        sc = {n: [] for n in (0, 10, 25, 50, 100)}
        for j in range(len(tr)):
            a = [h for k, h in enumerate(tr) if k != j]; pa = [h for k, h in enumerate(pa_tr) if k != j]; m = fit(a, pa, c, 100)
            for n in sc: sc[n].append(wll(pred(m, [tr[j]], [pa_tr[j]], n)[0], tr[j]))
        for n, v in sc.items():
            s = np.mean(v)
            if best is None or s < best[0] - 1e-12: best = (s, c, n)
    _, c, n = best; m = fit(tr, pa_tr, c, max(n, 1)); return pred(m, [r], [pa_r], n)[0], (c, n)


def main():
    t0 = time.time(); rows = PF.build(); tt = PF.test_truncation(); print('truncation', tt, flush=True); assert tt[1] == 0.
    from multiprocessing import Pool
    with Pool(18, initializer=init, initargs=(rows,)) as pool:
        res = []
        for z in pool.imap_unordered(one, range(FIRST, len(rows)), chunksize=1): res.append(z); print(len(res), z[0], round(time.time() - t0), flush=True)
    PR = {}; INFO = {}
    for i, o, inf in res:
        for k, v in o.items(): PR.setdefault(k, {})[i] = v
        INFO[i] = inf
    print('rolling done', round(time.time() - t0), flush=True)
    R2 = pickle.loads((R2F / 'preds.pkl').read_bytes()); MK = R2['MK']; idx = list(range(FIRST, len(rows)))
    for v in ('B0', 'DF4'): PR[v] = {i: R2['PR'][v][i] for i in idx}
    U = {v: {i: (R2['U'][v][i] if v in ('B0', 'DF4') else np.log(PR[v][i])) for i in idx} for v in PR}
    # c) market residual, 2026 only
    i26 = sorted(MK); assert len(i26) == 22
    for k, i in enumerate(i26):
        pa = MK[i]['pa']
        if k < 5: PR.setdefault('MR26', {})[i] = norm(pa); PR.setdefault('MRpre', {})[i] = norm(pa); continue
        tr = [rows[j] for j in i26[:k]]; assert all(h['T1'] < rows[i]['T1'] for h in tr)
        p, cfg = mr26(tr, rows[i], [MK[j]['pa'] for j in i26[:k]], pa); PR.setdefault('MR26', {})[i] = p; INFO[i]['MR26'] = cfg
        b = mrpre_fit([(np.log(MK[j]['pa']), np.log(PR['XGB'][j]), rows[j]['w']) for j in i26[:k]]); PR.setdefault('MRpre', {})[i] = P.soft(b[0] * np.log(pa) + b[1] * np.log(PR['XGB'][i])); INFO[i]['MRpre'] = b.tolist()
    for v in ('MR26', 'MRpre'): U[v] = {i: np.log(p) for i, p in PR[v].items()}
    # nested selection among rolling variants
    VR = [v for v in PR if v not in ('MR26', 'MRpre')]; LL = pd.DataFrame({v: [wll(PR[v][i], rows[i]) for i in idx] for v in VR}, index=idx); pick = {}
    for k, i in enumerate(idx):
        pick[i] = 'B0' if k < 10 else LL.loc[idx[:k]].mean().idxmin(); PR.setdefault('NESTED', {})[i] = PR[pick[i]][i]; U.setdefault('NESTED', {})[i] = U[pick[i]][i]
    pickle.dump(dict(PR=PR, U=U, INFO=INFO, pick=pick, idx=idx, i26=i26, rows=[{k: v for k, v in r.items()} for r in rows], MK=MK), open(ML / 'p1_preds.pkl', 'wb'))
    print('saved', round(time.time() - t0), flush=True)


if __name__ == '__main__': main()
