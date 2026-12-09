"""STEP 1 pre-race: benchmark table with calibration curves / slope-intercept, Kalshi and Polymarket market benchmarks."""
from r9 import *
from panels import add_devig
pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); D = pr['D']
PP = load_pkl(REV / 'round8' / 'cache' / 'prerace_preds.pkl')['P']
PRE = load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs']; I46 = [z['i'] for z in PRE]
PAN = load_pkl(CACHE / 'panels.pkl'); PM = PAN['pre_pm']
MODELS = ['DF4', 'ridge_logit', 'RF_4f', 'XGB_4f', 'grid_softmax', 'pool_DF4_mkt', 'kalshi_add']
EDG = np.array([0, .02, .05, .10, .20, .30, .50, .70, 1.0001])
CODE = {d['code']: i for i, d in enumerate(D)}


def met(p, w):
    p = np.asarray(p, float); y = np.zeros(len(p)); y[w] = 1; return dict(ll=-math.log(max(p[w], 1e-4)), brier=float(((p - y) ** 2).sum()), pw=float(p[w]), top1=float(np.argmax(p) == w))


def pm_vec(i):
    """Polymarket T1 additive de-vig mapped onto D[i]['ac'] (renormalised over the race's drivers)"""
    c = D[i]['code']
    if c not in PM: return None
    z = PM[c]; m = dict(zip(z['AC'], z['pa'])); v = np.array([m.get(a, np.nan) for a in D[i]['ac']], float)
    if np.isfinite(v).sum() < 3 or z['win'] != D[i]['ac'][D[i]['w']]: return None
    v = np.where(np.isfinite(v), v, .0002); return v / v.sum()


def calib_fit(p, y):
    """logistic y ~ a + b logit p (Newton)"""
    x = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); Z = np.column_stack([np.ones(len(x)), x]); b = np.array([0., 1.])
    for _ in range(30):
        q = 1 / (1 + np.exp(-Z @ b)); g = Z.T @ (q - y); H = (Z * (q * (1 - q))[:, None]).T @ Z + 1e-8 * np.eye(2); s = np.linalg.solve(H, g); b -= s
        if abs(s).max() < 1e-9: break
    return b


def calib(S, getp, b=2000):
    """pooled reliability curve and slope/intercept with race bootstrap (B=2000 for the logistic refits; declared deviation)"""
    rows = [(r, getp(i), np.arange(len(D[i]['ac'])) == D[i]['w']) for r, i in enumerate(S)]
    P = np.concatenate([x[1] for x in rows]); Y = np.concatenate([x[2] for x in rows]).astype(float); R = np.concatenate([np.full(len(x[1]), x[0]) for x in rows])
    bi = np.clip(np.digitize(P, EDG) - 1, 0, len(EDG) - 2); curve = []
    for k in range(len(EDG) - 1):
        m = bi == k; n = int(m.sum())
        if not n: curve.append(dict(bin=f'{EDG[k]:.2f}-{min(EDG[k + 1], 1):.2f}', n=0)); continue
        ph = Y[m].mean(); z = 1.96; den = 1 + z * z / n; cen = (ph + z * z / (2 * n)) / den; hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        curve.append(dict(bin=f'{EDG[k]:.2f}-{min(EDG[k + 1], 1):.2f}', n=n, pred=float(P[m].mean()), obs=float(ph), lo=cen - hw, hi=cen + hw))
    a, s = calib_fit(P, Y); rng = np.random.default_rng(SEED); nR = len(S); bs = []
    idx = [np.where(R == r)[0] for r in range(nR)]
    for _ in range(b):
        ii = np.concatenate([idx[r] for r in rng.integers(0, nR, nR)]); bs.append(calib_fit(P[ii], Y[ii]))
    bs = np.array(bs)
    return dict(curve=curve, intercept=dict(mean=float(a), lo=float(np.quantile(bs[:, 0], .025)), hi=float(np.quantile(bs[:, 0], .975))),
                slope=dict(mean=float(s), lo=float(np.quantile(bs[:, 1], .025)), hi=float(np.quantile(bs[:, 1], .975))), n_rows=len(P), n_races=nR)


def within(o):
    if o.get('lo90') is None: return 'n/a'
    if o['lo90'] >= -.05 and o['hi90'] <= .05: return 'within (shown)'
    if abs(o['mean']) <= .05: return 'within on average (not shown)'
    return 'outside (' + ('worse' if o['mean'] > 0 else 'better') + ')'


def main():
    res = dict(models=MODELS)
    P = {i: {m: np.asarray(PP[i][m]) for m in MODELS} for i in I46}
    pmv = {i: pm_vec(i) for i in range(len(D))}
    for i in I46:
        if pmv[i] is not None: P[i]['polymarket_add'] = pmv[i]
    M = {i: {m: met(v, D[i]['w']) for m, v in P[i].items()} for i in I46}
    res['table46'] = {m: {k: boot([M[i][m][k] for i in I46]) for k in ('ll', 'brier', 'pw', 'top1')} for m in MODELS}
    fam = multi({m: [M[i][m]['ll'] - M[i]['kalshi_add']['ll'] for i in I46] for m in MODELS if m != 'kalshi_add'})
    famb = multi({m: [M[i][m]['brier'] - M[i]['kalshi_add']['brier'] for i in I46] for m in MODELS if m != 'kalshi_add'})
    for m in fam:
        if not m.startswith('_'): fam[m]['within_005'] = within(fam[m])
    res['vs_kalshi_ll'] = fam; res['vs_kalshi_brier'] = famb
    res['calibration46'] = {m: calib(I46, lambda i, m=m: P[i][m]) for m in MODELS}
    # by year
    res['by_year_vs_kalshi'] = {y: {m: boot([M[i][m]['ll'] - M[i]['kalshi_add']['ll'] for i in I46 if str(D[i]['year']) == y]) for m in MODELS if m != 'kalshi_add'} for y in ('2025', '2026')}
    # ---------------- Polymarket
    IPK = [i for i in I46 if pmv[i] is not None]
    res['n_polymarket_T1_on_kalshi_races'] = len(IPK); res['polymarket_races_all'] = [D[i]['code'] for i in range(len(D)) if pmv[i] is not None]
    if len(IPK) >= 5:
        res['pm_vs_kalshi_common'] = dict(n=len(IPK), ll_pm=boot([M[i]['polymarket_add']['ll'] for i in IPK]), ll_k=boot([M[i]['kalshi_add']['ll'] for i in IPK]),
                                          pm_minus_k=boot([M[i]['polymarket_add']['ll'] - M[i]['kalshi_add']['ll'] for i in IPK]),
                                          brier_pm_minus_k=boot([M[i]['polymarket_add']['brier'] - M[i]['kalshi_add']['brier'] for i in IPK]))
        ad, co, t1 = [], [], []
        for i in IPK:
            a, b = P[i]['kalshi_add'], P[i]['polymarket_add']; ad.append(np.abs(a - b).mean()); t1.append(float(np.argmax(a) == np.argmax(b)))
            m = (a >= .01) & (b >= .01)
            if m.sum() >= 3: co.append(np.corrcoef(np.log(a[m] / (1 - a[m])), np.log(b[m] / (1 - b[m])))[0, 1])
        res['agreement'] = dict(mean_abs_diff=boot(ad), logit_corr=boot(co), top1_agree=boot(t1), max_abs_diff=float(max(np.abs(P[i]['kalshi_add'] - P[i]['polymarket_add']).max() for i in IPK)))
        res['vs_polymarket_ll_common'] = multi({m: [M[i][m]['ll'] - M[i]['polymarket_add']['ll'] for i in IPK] for m in MODELS if m != 'kalshi_add'} | {'kalshi_add': [M[i]['kalshi_add']['ll'] - M[i]['polymarket_add']['ll'] for i in IPK]})
        for m, o in res['vs_polymarket_ll_common'].items():
            if not m.startswith('_'): o['within_005'] = within(o)
    # Polymarket on all rolling races (incl. 2024 with no Kalshi): models (no Kalshi) minus Polymarket
    IP = [i for i in range(10, len(D)) if pmv[i] is not None]
    if len(IP) >= 5:
        base = ['DF4', 'ridge_logit', 'RF_4f', 'XGB_4f', 'grid_softmax']
        MP = {i: {m: met(PP[i][m], D[i]['w']) for m in base} | {'pm': met(pmv[i], D[i]['w']), 'pool_DF4_pm': met(np.exp(.5 * np.log(PP[i]['DF4']) + .5 * np.log(pmv[i])) / np.exp(.5 * np.log(PP[i]['DF4']) + .5 * np.log(pmv[i])).sum(), D[i]['w'])} for i in IP}
        res['pm_all'] = dict(n=len(IP), codes=[D[i]['code'] for i in IP], ll_pm=boot([MP[i]['pm']['ll'] for i in IP]),
                             vs_pm=multi({m: [MP[i][m]['ll'] - MP[i]['pm']['ll'] for i in IP] for m in base + ['pool_DF4_pm']}))
        for m, o in res['pm_all']['vs_pm'].items():
            if not m.startswith('_'): o['within_005'] = within(o)
        res['calibration_pm_all'] = calib(IP, lambda i: pmv[i])
    res['per_race'] = {D[i]['code']: M[i] for i in I46}
    jdump(res, HERE / 'prerace9.json')
    print('46 races')
    for m in MODELS:
        t = res['table46'][m]; f = fam.get(m); c = res['calibration46'][m]
        print(f'{m:14s} ll {fmtu(t["ll"])} brier {fmtu(t["brier"])} | slope {c["slope"]["mean"]:.2f} [{c["slope"]["lo"]:.2f},{c["slope"]["hi"]:.2f}] int {c["intercept"]["mean"]:+.2f}',
              '' if f is None else f'| -K {fmt(f)} holm {f["p_holm"]:.3f} {f["verdict"]} {f["within_005"]}')
    for k in ('pm_vs_kalshi_common', 'agreement'):
        if k in res: print(k, {a: (fmt(b) if isinstance(b, dict) else b) for a, b in res[k].items()})
    if 'vs_polymarket_ll_common' in res:
        for m, o in res['vs_polymarket_ll_common'].items():
            if not m.startswith('_'): print('  vsPM', m, fmt(o), o['verdict'], o['within_005'])
    if 'pm_all' in res:
        print('PM all', res['pm_all']['n'], fmtu(res['pm_all']['ll_pm']))
        for m, o in res['pm_all']['vs_pm'].items():
            if not m.startswith('_'): print('  ', m, fmt(o), o['verdict'], o['within_005'])


if __name__ == '__main__': main()
