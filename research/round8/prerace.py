"""Pre-race: Part C baseline table (82 rolling / 46 Kalshi) and Part B price->probability mappings at T1 (46). See PROTOCOL.md."""
from r8 import *
import math
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); D = pr['D']; PR = pr['PR']
X3 = load_pkl(REV / 'round3' / 'ml' / 'p1_preds.pkl')
R7 = load_pkl(REV / 'round7' / 'cache' / 'partA_preds.pkl'); P7 = R7['P']
PRE = load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs']
IDX = list(range(10, len(D))); I46 = [z['i'] for z in PRE]; assert I46 == sorted(I46) and I46 == R7['I46']
FE = ['lg', 'gap', 'cons', 'DF4']
LAMS = [.1, .3, 1, 3, 10, 30]


def soft(u): u = np.asarray(u, float); u = u - u.max(); e = np.exp(u); return e / e.sum()
def Xf(i): return np.column_stack([np.asarray(D[i]['f'][k], float) for k in FE])


def metrics(p, w):
    p = np.asarray(p, float); y = np.zeros(len(p)); y[w] = 1
    g = int((p > p[w] + 1e-12).sum()); e = int((np.abs(p - p[w]) <= 1e-12).sum())
    pc = np.clip(p, 1e-4, 1 - 1e-4); bll = float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean())
    return dict(bll=bll, top1=float(g == 0) / e, top3=0. if g >= 3 else min(1., (3 - g) / e), brier=float(((p - y) ** 2).sum()), ll=float(-math.log(max(p[w], 1e-4))), pw=float(p[w]))


# ---------------------------------------------------------------- conditional logit (winner likelihood)
def cl_fit(train, lam, pen='l2'):
    train = list(train); A = np.vstack([Xf(h) for h in train]); mu, sd = A.mean(0), A.std(0); sd = np.where(sd > 1e-9, sd, 1); k = len(FE)
    n = max(len(D[h]['ac']) for h in train); R = len(train); Z = np.zeros((R, n, k)); Mk = np.zeros((R, n), bool)
    for r, h in enumerate(train): m = len(D[h]['ac']); Z[r, :m] = (Xf(h) - mu) / sd; Mk[r, :m] = True
    W = np.array([D[h]['w'] for h in train]); ii = np.arange(R)
    def nll(b, need_h=True):
        u = np.where(Mk, Z @ b, -np.inf); mx = u.max(1, keepdims=True); e = np.where(Mk, np.exp(u - mx), 0.); p = e / e.sum(1, keepdims=True)
        f = -np.log(np.maximum(p[ii, W], 1e-300)).sum(); m = np.einsum('rd,rdk->rk', p, Z); g = -(Z[ii, W] - m).sum(0)
        H = np.einsum('rd,rdk,rdl->kl', p, Z, Z) - m.T @ m if need_h else None
        return f, g, H
    b = np.zeros(k)
    if pen == 'l2':
        for _ in range(100):
            f, g, H = nll(b); f += .5 * lam * b @ b; g = g + lam * b; H = H + lam * np.eye(k); s = np.linalg.solve(H, g); t = 1.
            while nll(b - t * s, False)[0] + .5 * lam * (b - t * s) @ (b - t * s) > f + 1e-12 and t > 1e-8: t /= 2
            b = b - t * s
            if abs(s).max() * t < 1e-9: break
    else:   # ISTA with backtracking on the L1 problem
        L = 1.
        for _ in range(3000):
            f, g, _ = nll(b, False)
            while True:
                z = b - g / L; bn = np.sign(z) * np.maximum(np.abs(z) - lam / L, 0); dlt = bn - b
                if nll(bn, False)[0] <= f + g @ dlt + .5 * L * dlt @ dlt + 1e-12: break
                L *= 2
            if np.abs(dlt).max() < 1e-8: b = bn; break
            b = bn; L = max(L / 1.5, 1e-3)
    return b, mu, sd


def cl_pred(th, i): b, mu, sd = th; return soft((Xf(i) - mu) / sd @ b)


def rolling_pen(pen):
    """rolling predictions for every lambda; lambda for race i chosen by mean rolling log loss over races 10..i-1 (>=5 races, else 1)"""
    RP = {lam: {i: cl_pred(cl_fit(range(i), lam, pen), i) for i in IDX} for lam in LAMS}; out = {}; ch = {}
    for i in IDX:
        prev = [h for h in IDX if h < i]
        if len(prev) >= 5: lam = min(LAMS, key=lambda l: np.mean([-math.log(max(RP[l][h][D[h]['w']], 1e-4)) for h in prev]))
        else: lam = 1
        out[i] = RP[lam][i]; ch[D[i]['code']] = lam
    return out, ch, RP


def main():
    P = {}; info = {}
    for i in IDX:
        q = {k: np.asarray(P7[i][k]) for k in ('uniform', 'slot_rate', 'grid_softmax', 'elo_driver', 'elo_team', 'elo_driver_team')}
        tr = list(range(i)); A = np.vstack([Xf(h) for h in tr]); y = np.concatenate([(np.arange(len(D[h]['ac'])) == D[h]['w']).astype(float) for h in tr])
        Aa = np.column_stack([np.ones(len(A)), A]); beta = np.linalg.lstsq(Aa, y, rcond=None)[0]; lp = np.column_stack([np.ones(len(Xf(i))), Xf(i)]) @ beta
        q['LPM'] = np.maximum(lp, 1e-4) / np.maximum(lp, 1e-4).sum(); info.setdefault('LPM_clipped', []).append(float((lp < 1e-4).mean()))
        q['MNL'] = cl_pred(cl_fit(tr, 1e-6), i)
        rf = RandomForestClassifier(n_estimators=500, max_depth=5, min_samples_leaf=5, random_state=SEED, n_jobs=4).fit(A, y); r = rf.predict_proba(Xf(i))[:, 1]; q['RF_4f'] = np.maximum(r, 1e-4) / np.maximum(r, 1e-4).sum()
        bs = xgb.XGBClassifier(n_estimators=100, max_depth=2, learning_rate=.1, min_child_weight=1, random_state=SEED, n_jobs=4).fit(A, y); r = bs.predict_proba(Xf(i))[:, 1]; q['XGB_4f'] = r / r.sum()
        q['XGB_r3_14f'] = np.asarray(X3['PR']['XGB'][i]); q['RF_r3_14f'] = np.asarray(X3['PR']['RF'][i])
        q['PL_B0'] = np.asarray(PR['B0'][i]); q['DF4'] = np.asarray(PR['DF4'][i])
        P[i] = q
    for pen, nm in (('l2', 'ridge_logit'), ('l1', 'lasso_logit')):
        o, ch, _ = rolling_pen(pen); info[nm + '_lambda'] = ch
        for i in IDX: P[i][nm] = o[i]
    # ---------------- market mappings at T1 (Part B pre-race)
    MP = {}
    for n, z in enumerate(PRE):
        i = z['i']; m = z['MK']['T1']; assert z['ac'] == D[i]['ac'] and z['win'] == D[i]['w']
        mid = np.where(np.isfinite(m['mid']) & (np.asarray(m['mid']) > 0), m['mid'], .0005); pa = np.asarray(m['pa'], float)
        prev = PRE[:n]; q = dict(raw_mid=mid, prop=mid / mid.sum(), additive=pa)
        if len(prev) >= 5:
            mw = [(np.where(np.isfinite(x['MK']['T1']['mid']) & (np.asarray(x['MK']['T1']['mid']) > 0), x['MK']['T1']['mid'], .0005), x['win']) for x in prev]
            k = fit_power_pre(mw); Xr = np.concatenate([lgt(x['MK']['T1']['pa']) for x in prev])[:, None]; yr = np.concatenate([(np.arange(len(x['ac'])) == x['win']).astype(float) for x in prev])
            lr = LogisticRegression(C=1., max_iter=2000).fit(Xr, yr); rc = lr.predict_proba(lgt(pa)[:, None])[:, 1]; q['recal'] = rc / rc.sum()
            info.setdefault('recal_coef', {})[z['code']] = [float(lr.intercept_[0]), float(lr.coef_[0][0])]
        else: k = 1.; q['recal'] = pa
        info.setdefault('power_k', {})[z['code']] = k; q['power'] = soft(k * np.log(mid)); q['shin'] = shin1(mid)
        MP[i] = q
        P[i]['kalshi_add'] = pa; P[i]['pool_DF4_mkt'] = soft(.5 * np.log(P[i]['DF4']) + .5 * np.log(pa))
    for i in P:
        for k, v in P[i].items(): assert abs(v.sum() - 1) < 1e-6 and len(v) == len(D[i]['ac']), (k, i)
    (CACHE / 'prerace_preds.pkl').write_bytes(pickle.dumps(dict(P=P, MP=MP, info=info)))
    res = dict(info=info, tables={}, families={})
    M = {i: {k: metrics(v, D[i]['w']) for k, v in P[i].items()} for i in IDX}
    base = ['uniform', 'slot_rate', 'grid_softmax', 'elo_driver', 'elo_team', 'elo_driver_team', 'LPM', 'MNL', 'ridge_logit', 'lasso_logit', 'RF_4f', 'XGB_4f', 'RF_r3_14f', 'XGB_r3_14f', 'PL_B0', 'DF4']
    for setname, S, ref, models in (('82', IDX, 'DF4', base), ('46', I46, 'kalshi_add', base + ['kalshi_add', 'pool_DF4_mkt'])):
        res['tables'][setname] = {m: {met: boot([M[i][m][met] for i in S]) for met in ('top1', 'top3', 'brier', 'll', 'pw')} for m in models}
        res['families'][setname] = dict(ref=ref, ll=multi({m: [M[i][m]['ll'] - M[i][ref]['ll'] for i in S] for m in models if m != ref}),
                                        brier=multi({m: [M[i][m]['brier'] - M[i][ref]['brier'] for i in S] for m in models if m != ref}))
    res['families']['46_vs_DF4'] = dict(ref='DF4', ll=multi({m: [M[i][m]['ll'] - M[i]['DF4']['ll'] for i in I46] for m in ['kalshi_add', 'pool_DF4_mkt', 'XGB_4f', 'MNL', 'ridge_logit', 'LPM']}))
    # Part B pre-race
    MM = {i: {k: metrics(v, D[i]['w']) for k, v in MP[i].items()} for i in I46}
    maps = ['raw_mid', 'prop', 'additive', 'power', 'shin', 'recal']; res['mapping'] = {}
    for setname, S in (('46', I46), ('41_last', I46[5:]), ('2025', [i for i in I46 if D[i]['year'] == 2025]), ('2026', [i for i in I46 if D[i]['year'] == 2026])):
        T = {m: {met: boot([MM[i][m][met] for i in S]) for met in ('top1', 'top3', 'brier', 'll', 'pw', 'bll')} for m in maps}
        fam = multi({m: [MM[i][m]['ll'] - MM[i]['additive']['ll'] for i in S] for m in maps if m != 'additive'})
        famb = multi({m: [MM[i][m]['brier'] - MM[i]['additive']['brier'] for i in S] for m in maps if m != 'additive'})
        fambl = multi({m: [MM[i][m]['bll'] - MM[i]['additive']['bll'] for i in S] for m in maps if m != 'additive'})
        best = min(maps, key=lambda m: T[m]['ll']['mean'])
        vb = multi({m: [MM[i][m]['ll'] - MM[i][best]['ll'] for i in S] for m in maps if m != best})
        res['mapping'][setname] = dict(table=T, vs_additive_ll=fam, vs_additive_brier=famb, vs_additive_bll=fambl, best=best, others_minus_best=vb)
    res['per_race'] = {D[i]['code']: M[i] for i in IDX}; res['per_race_mapping'] = {D[i]['code']: MM[i] for i in I46}
    jdump(res, HERE / 'prerace.json')
    for s in ('82', '46'):
        print('== table', s)
        for m, t in res['tables'][s].items():
            f = res['families'][s]['ll'].get(m)
            print(f'{m:16s} top1 {fmtu(t["top1"],2)} top3 {fmtu(t["top3"],2)} brier {fmtu(t["brier"])} ll {fmtu(t["ll"])} pw {fmtu(t["pw"])}', '' if f is None else f'| dll {fmt(f)} holm {f["p_holm"]:.3f} {f["verdict"]}')
    for s, v in res['mapping'].items():
        print('== mapping', s, 'best', v['best'])
        for m, t in v['table'].items():
            f = v['vs_additive_ll'].get(m); fb = v['vs_additive_brier'].get(m); fl = v['vs_additive_bll'].get(m); print(f'{m:9s} ll {fmtu(t["ll"])} brier {fmtu(t["brier"])} bll {fmtu(t["bll"],4)} pw {fmtu(t["pw"])}', '' if f is None else f'| -add {fmt(f)} holm {f["p_holm"]:.3f} {f["verdict"]} | brier {fmt(fb)} {fb["verdict"]} | bll {fmt(fl,4)} {fl["verdict"]}')
    print('lambda last', {k: list(v.values())[-3:] for k, v in info.items() if k.endswith('_lambda')})


def lgt(p): p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def fit_power_pre(mw):
    f = lambda k: -np.mean([math.log(max(soft(k * np.log(m))[w], 1e-4)) for m, w in mw]); g = np.linspace(.5, 3, 26); k = g[np.argmin([f(x) for x in g])]
    for h in (.05, .01): z = k + np.arange(-5, 6) * h; z = z[z > 0]; k = z[np.argmin([f(x) for x in z])]
    return float(k)


def shin1(pi):
    pi = np.asarray(pi, float); S = pi.sum()
    if S <= 1: return pi / S
    tot = lambda z: (np.sqrt(z * z + 4 * (1 - z) * pi * pi / S) - z).sum() / (2 * (1 - z)); lo, hi = 0., .99
    for _ in range(80):
        z = (lo + hi) / 2
        if tot(z) > 1: lo = z
        else: hi = z
    p = (np.sqrt(z * z + 4 * (1 - z) * pi * pi / S) - z) / (2 * (1 - z)); return p / p.sum()


if __name__ == '__main__': main()
