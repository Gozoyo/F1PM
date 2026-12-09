"""Round 12 pre-race: where do the ensemble weights come from, and how much of them is over-fitting?
Inputs (read-only): round8 rolling out-of-sample pre-race predictions (DF4, RF_4f; each fitted only on earlier races), Kalshi T1 additive de-vig
prices (round6 recs). Pool: log-linear (geometric) pi ∝ DF4^wD · RF^wR · K^wK, wD + wR + wK = 1.
1) weight surface on the 46 Kalshi races (descriptive, in-sample) + race-bootstrap distribution of the best weight -> how flat / how identified
2) nested chronological selection: the weight used for race t is chosen on races < t only (grid argmin, with / without shrinkage to a prior);
   compared with fixed, pre-declared weights (1/3 each; .25/.25/.5)
3) season split: best weights per season and cross-season transfer
4) the same for the 82-race DF4/RF pair (no market)"""
from r12 import *
pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); D = pr['D']
PP = load_pkl(REV / 'round8' / 'cache' / 'prerace_preds.pkl')['P']
PRE = load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs']; I46 = sorted(z['i'] for z in PRE); I82 = sorted(PP)
STEP = .05
GRID3 = [(a, b, round(1 - a - b, 10)) for a in np.arange(0, 1 + 1e-9, STEP) for b in np.arange(0, 1 + 1e-9, STEP) if a + b <= 1 + 1e-9]
GRID3 = [tuple(float(round(x, 2)) for x in g) for g in GRID3]
GRID2 = [(float(round(a, 2)), float(round(1 - a, 2))) for a in np.arange(0, 1 + 1e-9, STEP)]


def norm(v): v = np.maximum(np.asarray(v, float), 1e-6); return v / v.sum()


def LLmat(S, names, grid):
    """(races, grid) log loss of the winner under geometric pooling"""
    out = np.zeros((len(S), len(grid)))
    for r, i in enumerate(S):
        L = np.array([np.log(norm(PP[i][n])) for n in names]); w = D[i]['w']
        for g, ws in enumerate(grid):
            l = np.asarray(ws) @ L; l = l - l.max(); p = np.exp(l); p /= p.sum(); out[r, g] = -math.log(max(p[w], 1e-4))
    return out


def surface(M, grid, prior):
    m = M.mean(0); g0 = int(np.argmin(m)); n = M.shape[0]
    I = np.random.default_rng(SEED).integers(0, n, (B, n)); bm = np.stack([M[ix].mean(0) for ix in I[:2000]])   # 2000 resamples are enough for argmin shares
    am = np.bincount(bm.argmin(1), minlength=len(grid)) / len(bm)
    d = M - M[:, [g0]]                                    # per-race difference to the in-sample best
    se = d.std(0, ddof=1) / math.sqrt(n)
    flat = [list(grid[g]) for g in range(len(grid)) if m[g] - m[g0] <= se[g] + 1e-12]   # within one paired SE of the best
    ip = grid.index(prior)
    return dict(best=list(grid[g0]), best_ll=float(m[g0]), prior=list(prior), prior_ll=float(m[ip]), prior_minus_best=boot(M[:, ip] - M[:, g0]),
                n_within_1se=len(flat), share_within_1se=len(flat) / len(grid), within_1se=flat,
                boot_argmin_top=[(list(grid[g]), float(am[g])) for g in np.argsort(-am)[:8]],
                boot_mean_weight=(np.array(grid)[bm.argmin(1)]).mean(0).tolist(), boot_sd_weight=(np.array(grid)[bm.argmin(1)]).std(0).tolist(),
                ll_grid={','.join(f'{x:.2f}' for x in grid[g]): float(m[g]) for g in range(len(grid))})


def nested(M, grid, prior, warm=10, n0s=(0, 5, 10, 20, 40), nbag=200):
    """weight for race t chosen on races < t only.
    'nested n0=k': w_t = t/(t+k) * argmin_{s<t} + k/(t+k) * prior  (the prior counts as k races of evidence), snapped to the grid
    'bagged': mean of the argmin over nbag bootstrap resamples of the earlier races (variance reduction, no prior)"""
    G = np.array(grid); ip = grid.index(prior); out = {}; W = {}; rng = np.random.default_rng(SEED)
    def snap(w): return int(np.argmin(((G - w) ** 2).sum(1)))
    for n0 in n0s:
        sc, ws = [], []
        for t in range(warm, M.shape[0]):
            g = int(np.argmin(M[:t].mean(0))); w = (t * G[g] + n0 * np.array(prior)) / (t + n0); g = snap(w); sc.append(M[t, g]); ws.append(list(grid[g]))
        out[f'nested n0={n0}'] = np.array(sc); W[f'nested n0={n0}'] = ws
    sc, ws = [], []
    for t in range(warm, M.shape[0]):
        I = rng.integers(0, t, (nbag, t)); am = np.array([int(np.argmin(M[ix].mean(0))) for ix in I]); w = G[am].mean(0); g = snap(w); sc.append(M[t, g]); ws.append(list(grid[g]))
    out['bagged'] = np.array(sc); W['bagged'] = ws
    out['fixed prior'] = M[warm:, ip]
    return out, W


def season_split(S, M, grid):
    yrs = np.array([D[i]['year'] for i in S]); res = {}
    for y in sorted(set(yrs)):
        a = M[yrs == y].mean(0); res[int(y)] = dict(n=int((yrs == y).sum()), best=list(grid[int(np.argmin(a))]), best_ll=float(a.min()))
    ys = sorted(set(yrs))
    if len(ys) >= 2:
        for y in ys:
            o = [z for z in ys if z != y]; mo = M[np.isin(yrs, o)].mean(0); g = int(np.argmin(mo))
            res[f'transfer_to_{int(y)}'] = dict(w_from_other=list(grid[g]), ll=float(M[yrs == y, g].mean()), ll_own_best=res[int(y)]['best_ll'])
    return res


def main():
    out = {}
    # ---- 3 models, 46 Kalshi races
    S = I46; names = ['DF4', 'RF_4f', 'kalshi_add']; M = LLmat(S, names, GRID3); prior = (.25, .25, .5)
    srf = surface(M, GRID3, prior)
    eq = GRID3.index((.35, .35, .3)) if (.35, .35, .3) in GRID3 else None
    marg = {}
    for k, nm in enumerate(('DF4', 'RF', 'Kalshi')):   # profile: best LL for each value of one weight
        marg[nm] = {f'{v:.2f}': float(min(M.mean(0)[g] for g in range(len(GRID3)) if abs(GRID3[g][k] - v) < 1e-9)) for v in np.arange(0, 1 + 1e-9, STEP)}
    sc, W = nested(M, GRID3, prior)
    ref = M[10:, GRID3.index((0., 0., 1.))]   # Kalshi alone
    fam = multi({k: v - ref for k, v in sc.items()})
    out['46'] = dict(n=len(S), years={int(y): int(sum(D[i]['year'] == y for i in S)) for y in sorted({D[i]['year'] for i in S})}, surface=srf, profile=marg,
                     nested={k: dict(ll=boot(v), minus_kalshi=fam[k], weights_last=W.get(k, [None])[-1], weights_path=W.get(k)) for k, v in sc.items()},
                     kalshi_ll_tests=boot(ref), season=season_split(S, M, GRID3),
                     named={nm: dict(ll=boot(M[:, GRID3.index(w)]), minus_kalshi=boot(M[:, GRID3.index(w)] - M[:, GRID3.index((0., 0., 1.))]))
                            for nm, w in (('Kalshi', (0., 0., 1.)), ('DF4', (1., 0., 0.)), ('RF', (0., 1., 0.)), ('1/3 each', (.35, .35, .3)), ('.25/.25/.5', (.25, .25, .5)),
                                          ('.2/.2/.6', (.2, .2, .6)), ('DF4+K .5/.5', (.5, 0., .5)), ('RF+K .5/.5', (0., .5, .5)), ('best in-sample', tuple(srf['best'])))})
    # ---- 2 models, 82 races (no market)
    S = I82; M2 = LLmat(S, ['DF4', 'RF_4f'], GRID2); srf2 = surface(M2, GRID2, (.5, .5)); sc2, W2 = nested(M2, GRID2, (.5, .5))
    ref2 = M2[10:, GRID2.index((1., 0.))]; fam2 = multi({k: v - ref2 for k, v in sc2.items()})
    out['82'] = dict(n=len(S), surface=srf2, nested={k: dict(ll=boot(v), minus_DF4=fam2[k], weights_last=W2.get(k, [None])[-1]) for k, v in sc2.items()},
                     season=season_split(S, M2, GRID2), curve={f'{g[0]:.2f}': float(M2.mean(0)[j]) for j, g in enumerate(GRID2)})
    jdump(out, HERE / 'prerace12.json'); (CACHE / 'prerace12.pkl').write_bytes(pickle.dumps(dict(M46=M, M82=M2, GRID3=GRID3, GRID2=GRID2, I46=I46, I82=I82)))
    s = out['46']['surface']
    print('46 best', s['best'], round(s['best_ll'], 4), 'prior', s['prior_ll'], 'prior-best', fmt(s['prior_minus_best']), 'within1se', s['n_within_1se'], '/', len(GRID3))
    print('boot argmin top', s['boot_argmin_top'][:5], 'boot mean w', np.round(s['boot_mean_weight'], 3), 'sd', np.round(s['boot_sd_weight'], 3))
    print('profile', {k: {kk: round(vv, 3) for kk, vv in v.items() if kk in ('0.00', '0.25', '0.50', '0.75', '1.00')} for k, v in marg.items()})
    for k, v in out['46']['nested'].items(): print('  ', k, fmtu(v['ll']), '-K', fmt(v['minus_kalshi']), v['minus_kalshi']['verdict'], v['weights_last'])
    print('  Kalshi tests', fmtu(out['46']['kalshi_ll_tests']))
    for k, v in out['46']['named'].items(): print('  named', k, fmtu(v['ll']), fmt(v['minus_kalshi']))
    print('season', out['46']['season'])
    s = out['82']['surface']; print('82 best', s['best'], s['best_ll'], 'prior .5/.5', s['prior_ll'], fmt(s['prior_minus_best']), 'within1se', s['n_within_1se'])
    for k, v in out['82']['nested'].items(): print('  ', k, fmtu(v['ll']), '-DF4', fmt(v['minus_DF4']), v['weights_last'])
    print('season82', out['82']['season'])


if __name__ == '__main__': main()
