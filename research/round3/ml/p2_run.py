"""Part 2: minute-level gradient-boosted market-residual model, 18 dry 2026 races LORO (see PROTOCOL.md). Austin is not loaded here."""
from mlcommon import *
sys.path[:0] = [str(V3 / 'core')]
import xgboost as xgb, pandas as pd, time, glob, math
FB = ['run', 'rank', 'gap', 'ahead', 'behind', 'rem', 'fr', 'soft', 'med', 'hard', 'age', 'stops', 'owed', 'inpit', 'SC', 'VSC', 'RED', 'need', 'statage']
RAWB = ['run', 'rank', 'gap', 'ahead', 'behind', 'rem', 'fr', 'soft', 'med', 'hard', 'age', 'stops', 'owed', 'inpit', 'GREEN', 'SC', 'VSC', 'RED', 'loss', 'gpos', 'qgap',
        'pace', 'pace5', 'nclean', 'eff', 'effrank', 'eff2', 'need', 'leadlap', 'statage']   # = arms/B/features.RAW (asserted below via table width)
CFG = [dict(max_depth=d, min_child_weight=m) for d in (1, 2, 3) for m in (20, 100)]; NR = [0, 25, 50, 100, 200, 400]
VARS = dict(GBR=('a3',), GBR_noA3=(), GBR_pre=('a3', 'bg'))


def lgt(p): p = np.clip(p, 1e-5, 1 - 1e-5); return np.log(p / (1 - p))


def race_data(c, Z, tab, a3, bg):
    """design (minutes, cars, features) from the panel Z (market), Arm B table (state), A3 and B_gbm probabilities; row k uses only minute <= k"""
    assert (tab['G'] == Z['G']).all() and list(tab['AC']) == list(Z['AC']), c; R = tab['R'].astype(float); assert R.shape[-1] == len(RAWB)
    n, m = Z['pa'].shape; lm = lgt(Z['pa']); dm = np.vstack([np.zeros((1, m)), np.diff(lm, axis=0)])
    cols = [R[..., RAWB.index(k)] for k in FB] + [lm, dm, np.broadcast_to(np.arange(n)[:, None], (n, m)).astype(float)]; names = FB + ['mkt', 'dmkt', 'minute']
    ex = dict(a3=(lgt(a3), 'A3'), bg=(lgt(bg), 'Bgbm'))
    return np.stack(cols, -1), names, lm, ex


def load_all(codes):
    import panel as Q
    A = pickle.loads((V3 / 'arms/A/preds.pkl').read_bytes()); Bp = pickle.loads((V3 / 'arms/B/preds.pkl').read_bytes()); out = {}
    for c in codes:
        Z = Q.load(c); tab = pickle.loads((V3 / 'arms/B/cache' / f'tab_{c}.pkl').read_bytes()); f = glob.glob(str(V3 / 'arms/A/cache' / f'p_{c}_*.pkl')); assert len(f) == 1, (c, f)
        a3 = pickle.loads(Path(f[0]).read_bytes())['A3']; assert a3.shape == Z['pa'].shape
        X, names, lm, ex = race_data(c, Z, tab, a3, Bp['B_gbm'][c]); out[c] = dict(X=X, names=names, lm=lm, ex=ex, w=Z['w'], n=len(Z['G']), AC=Z['AC'])
    return out


def design(d, extra):
    X = d['X']; nm = list(d['names'])
    for e in extra: X = np.concatenate([X, d['ex'][e][0][..., None]], -1); nm.append(d['ex'][e][1])
    return X, nm


def mats(D, codes, extra):
    Xs, ys, ws, bs = [], [], [], []
    for c in codes:
        d = D[c]; X, _ = design(d, extra); n, m, f = X.shape; Xs.append(X.reshape(-1, f)); y = np.zeros((n, m)); y[:, d['w']] = 1; ys.append(y.ravel()); ws.append(np.full(n * m, 100. / n)); bs.append(d['lm'].ravel())
    return xgb.DMatrix(np.vstack(Xs), label=np.concatenate(ys), weight=np.concatenate(ws), base_margin=np.concatenate(bs))


def fit(D, codes, extra, cfg, n):
    return xgb.train(dict(objective='binary:logistic', eta=.05, subsample=.8, colsample_bytree=.8, nthread=1, seed=SEED, **{'lambda': 10.}, **cfg), mats(D, codes, extra), n)


def predict(m, d, extra, n):
    if n == 0 or m is None: p = 1 / (1 + np.exp(-d['lm']))
    else:
        X, _ = design(d, extra); s = X.shape; p = m.predict(xgb.DMatrix(X.reshape(-1, s[-1]), base_margin=d['lm'].ravel()), iteration_range=(0, n)).reshape(s[:2])
    p = np.maximum(p, 1e-4); return p / p.sum(1, keepdims=True)


def rll(p, w): return float(-np.log(np.clip(p[:, w], 1e-4, 1)).mean())


def choose(D, train, extra):
    """grouped 6-fold CV over the training races -> (cfg, rounds)"""
    g = np.random.default_rng(SEED).permutation(len(train)) % 6; sc = {}
    for ci, cfg in enumerate(CFG):
        for k in range(6):
            a = [c for c, z in zip(train, g) if z != k]; v = [c for c, z in zip(train, g) if z == k]; m = fit(D, a, extra, cfg, max(NR))
            for c in v:
                for n in NR: sc.setdefault((ci, n), []).append(rll(predict(m, D[c], extra, n), D[c]['w']))
    (ci, n), s = min(((k, np.mean(v)) for k, v in sc.items()), key=lambda z: (round(z[1], 10), z[0][1]))
    return CFG[ci], n, {f'{a}|{b}': float(np.mean(v)) for (a, b), v in sc.items()}


def job(a):
    var, test, train = a; D = DATA; assert test not in train; extra = VARS[var]; cfg, n, cv = choose(D, train, extra)
    m = fit(D, train, extra, cfg, n) if n else None; p = predict(m, D[test], extra, n); imp = m.get_score(importance_type='gain') if m else {}
    return var, test, p, dict(cfg=cfg, n=n, gain=imp, names=design(D[test], extra)[1])


def init(D): global DATA; DATA = D


def check_trunc(D):
    """the minute-change input at minute k is unchanged when later minutes are removed"""
    import panel as Q; mx = 0.
    for c in list(D)[:4]:
        Z = Q.load(c)
        for k in (0, 3, 20, D[c]['n'] - 1):
            lm = lgt(Z['pa'][:k + 1]); dm = np.vstack([np.zeros((1, lm.shape[1])), np.diff(lm, axis=0)])[-1]; mx = max(mx, float(np.abs(dm - D[c]['X'][k, :, D[c]['names'].index('dmkt')]).max()))
    return mx


def main():
    t0 = time.time(); ev = json.loads((V3 / 'races.json').read_text())['eval']; assert 'UNIS' not in ev and len(ev) == 18
    D = load_all(ev); tc = check_trunc(D); print('trunc', tc, 'load', round(time.time() - t0), flush=True); assert tc == 0.
    jobs = [(v, c, [x for x in ev if x != c]) for v in VARS for c in ev]
    from multiprocessing import Pool
    with Pool(4, initializer=init, initargs=(D,)) as pool:
        res = []
        for z in pool.imap_unordered(job, jobs, chunksize=1): res.append(z); print(len(res), z[0], z[1], z[3]["cfg"], z[3]["n"], round(time.time() - t0), flush=True)
    PR = {}; INFO = {}
    for v, c, p, inf in res: PR.setdefault(v, {})[c] = p; INFO.setdefault(v, {})[c] = inf
    pickle.dump(dict(PR=PR, INFO=INFO, ev=ev), open(ML / 'p2_preds.pkl', 'wb')); print('done', round(time.time() - t0), flush=True)
    for v in VARS: print(v, {c: (INFO[v][c]['cfg']['max_depth'], INFO[v][c]['cfg']['min_child_weight'], INFO[v][c]['n']) for c in ev})


if __name__ == '__main__': main()
